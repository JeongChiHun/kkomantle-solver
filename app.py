import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
import streamlit as st

VECTOR_PATH = Path("data/ko_vectors.npz")
BASE_URL = "https://semantle-ko.newsjel.ly"
TOLERANCE = 0.05
MAX_ATTEMPTS = 200

st.set_page_config(page_title="꼬맨틀 AI 자동 해결기", page_icon="🎯", layout="centered")


def generate_all_pos_variants(word: str) -> list[str]:
    """상위권 단어가 떴을 때 시도해 볼 모든 기본형·품사 변형 후보 생성"""
    variants: list[str] = []
    if len(word) < 2:
        return variants

    last = word[-1]
    stem = word[:-1]

    # 1) ㄹ 받침 활용형: '빛날' -> '빛나다', '빛나', '빛나기'
    code = ord(last)
    if 0xAC00 <= code <= 0xD7A3 and (code - 0xAC00) % 28 == 8:
        base_char = chr(code - 8)
        no_rieul = stem + base_char
        variants.extend([no_rieul + "다", no_rieul, no_rieul + "기"])

    # 2) 흔한 어미/조사 제거 후 기본형 확장
    for end in (
        "은", "는", "ㄴ", "게", "고", "며", "면", "어", "아",
        "지", "니", "을", "를", "히", "음", "기",
    ):
        if word.endswith(end) and len(word) > len(end):
            s = word[: -len(end)]
            variants.extend([s + "다", s + "하다", s + "나다", s, s + "기"])

    # 3) 명사 <-> 동사('하다') 상호 변환
    if word.endswith("하다") and len(word) >= 4:
        variants.append(word[:-2])
    elif not word.endswith("다"):
        variants.extend([word + "하다", word + "다", word + "나다"])

    seen = set()
    result = []
    for v in variants:
        if v != word and 2 <= len(v) <= 6 and v not in seen:
            seen.add(v)
            result.append(v)
    return result


@st.cache_resource(show_spinner="벡터 데이터를 불러오는 중입니다...")
def load_vectors():
    data = np.load(VECTOR_PATH, allow_pickle=True)
    words = data["words"]
    vectors = data["vectors"].astype(np.float32)
    word_to_idx = {str(w): i for i, w in enumerate(words)}
    return words, vectors, word_to_idx


def fetch_puzzle_number(session: requests.Session) -> int | None:
    """공식 사이트 메인 HTML에서 오늘의 회차 번호를 추출 (실패 시 날짜 기준 계산)"""
    try:
        resp = session.get(BASE_URL, timeout=5)
        resp.raise_for_status()
        # 페이지 내 puzzleNumber 등 숫자 패턴 탐색
        m = re.search(r'"puzzleNumber"\s*:\s*(\d+)', resp.text)
        if m:
            return int(m.group(1))
        m2 = re.search(r'오늘의 꼬맨틀[^\d]*(\d+)', resp.text)
        if m2:
            return int(m2.group(1))
    except Exception:
        pass
    return None


def guess_via_api(
    session: requests.Session, puzzle_num: int, word: str
) -> tuple[bool, float | None, int | None, str]:
    """공식 꼬맨틀 API(/guess/{회차}/{단어})로 직접 유사도와 순위를 조회"""
    url = f"{BASE_URL}/guess/{puzzle_num}/{word}"
    try:
        resp = session.get(url, timeout=3)
        if resp.status_code != 200:
            return False, None, None, f"HTTP {resp.status_code}"

        data = resp.json()
        if "error" in data:
            return False, None, None, str(data["error"])

        # 응답 형식: {"sim": 0.5189, "rank": 19, ...} (사이트에 따라 sim이 0~1 또는 0~100)
        sim_raw = data.get("sim")
        if sim_raw is None:
            return False, None, None, "유사도 없음"

        sim_val = float(sim_raw)
        if -1.0 <= sim_val <= 1.0 and abs(sim_val) > 0:
            # 0~1 스케일일 경우 100점 만점으로 변환 (단, 정답 1.0 포함)
            sim_val = round(sim_val * 100.0, 2)
        else:
            sim_val = round(sim_val, 2)

        rank_raw = data.get("rank")
        rank_val = int(rank_raw) if isinstance(rank_raw, (int, float)) else None
        rank_str = "정답!" if sim_val >= 99.99 else (f"{rank_val}위" if rank_val is not None else "1000위 이상")
        return True, sim_val, rank_val, rank_str
    except Exception as e:
        return False, None, None, str(e)


class PrecisionSemantleSolver:
    def __init__(self, words, vectors, word_to_idx) -> None:
        self.words = words
        self.vectors = vectors
        self.word_to_idx = word_to_idx
        self.tried_indices: set[int] = set()
        self.tried_words: set[str] = set()
        self.priority_queue: list[str] = []

        self.common_limit = min(30000, len(self.words))
        self.is_common = np.arange(len(self.words)) < self.common_limit

        self.max_errors: np.ndarray = np.zeros(len(self.words), dtype=np.float32)
        self.sum_errors: np.ndarray = np.zeros(len(self.words), dtype=np.float32)
        self.valid_mask: np.ndarray = np.ones(len(self.words), dtype=bool)

        self.best_idx: int | None = None
        self.best_word: str | None = None
        self.best_sim: float = -999.0
        self.best_rank: int | None = None

    def mark_tried(self, word: str) -> None:
        self.tried_words.add(word)
        if word in self.word_to_idx:
            idx = self.word_to_idx[word]
            self.tried_indices.add(idx)
            self.valid_mask[idx] = False

    def update(self, word: str, actual_similarity: float, rank_val: int | None = None) -> None:
        self.tried_words.add(word)

        # 유사도 30 이상 또는 100위 이내면 품사 변형을 최우선 큐에 추가 (벡터에 없어도 직격!)
        if (rank_val is not None and rank_val <= 100) or actual_similarity >= 30.0:
            for v in generate_all_pos_variants(word):
                if v not in self.tried_words and v not in self.priority_queue:
                    self.priority_queue.append(v)

        if word not in self.word_to_idx:
            return

        idx = self.word_to_idx[word]
        self.tried_indices.add(idx)
        self.valid_mask[idx] = False

        is_better_rank = rank_val is not None and (
            self.best_rank is None or rank_val < self.best_rank
        )
        if is_better_rank or actual_similarity > self.best_sim:
            self.best_idx = idx
            self.best_word = word
            self.best_sim = actual_similarity
            if rank_val is not None:
                self.best_rank = rank_val

        expected = np.dot(self.vectors, self.vectors[idx]) * 100.0
        err = np.abs(expected - actual_similarity)

        self.max_errors = np.maximum(self.max_errors, err)
        self.sum_errors += err
        self.valid_mask &= err <= TOLERANCE

    def pick_next_word(self) -> tuple[str, str]:
        while self.priority_queue:
            cand = self.priority_queue.pop(0)
            if cand not in self.tried_words:
                return cand, f"품사변형 직격('{cand}')"

        remaining = int(self.valid_mask.sum())

        if 0 < remaining <= 50:
            scores = self.sum_errors.copy()
            scores[~self.valid_mask] = np.inf
            scores = scores + np.where(self.is_common, 0.0, 0.05)
            best_idx = int(np.argmin(scores))
            return str(self.words[best_idx]), f"정밀소거 직격 (후보 {remaining}개)"

        in_hot_zone = (
            self.best_rank is not None and self.best_rank <= 100
        ) or (self.best_sim >= 30.0)
        if in_hot_zone and self.best_idx is not None:
            sim_to_best = np.dot(self.vectors, self.vectors[self.best_idx]) * 100.0
            scores = -sim_to_best
            scores = np.where(self.valid_mask, scores - 10.0, scores)
            scores = np.where(self.is_common, scores, scores + 20.0)
            for t in self.tried_indices:
                scores[t] = np.inf
            best_idx = int(np.argmin(scores))
            return str(self.words[best_idx]), f"연관단어 집중('{self.best_word}' 주변)"

        if remaining > 0:
            scores = self.sum_errors.copy()
            scores[~self.valid_mask] = np.inf
            common_remaining = int((self.valid_mask & self.is_common).sum())
            if common_remaining > 0:
                scores[~self.is_common] = np.inf
                mode = f"일상단어 정밀소거 ({common_remaining:,}개)"
            else:
                mode = f"전체 정밀소거 ({remaining:,}개)"
            best_idx = int(np.argmin(scores))
            return str(self.words[best_idx]), mode

        scores = self.max_errors.copy()
        scores = np.where(self.is_common, scores, scores + 0.5)
        for t in self.tried_indices:
            scores[t] = np.inf
        best_idx = int(np.argmin(scores))
        return str(self.words[best_idx]), f"근접오차 (최대오차 {scores[best_idx]:.3f})"


def main():
    st.title("🎯 꼬맨틀 AI 자동 해결기")
    st.caption("버튼 한 번이면 오늘의 꼬맨틀 정답을 자동으로 찾아줍니다.")

    if not VECTOR_PATH.exists():
        st.error("`data/ko_vectors.npz` 파일이 없습니다. 경로를 확인해 주세요.")
        return

    words, vectors, word_to_idx = load_vectors()

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})

    # 자동 감지한 회차 번호를 기본값으로 보여주고, 필요하면 직접 수정 가능
    detected_puzzle = fetch_puzzle_number(session) or 1
    puzzle_num = st.number_input(
        "꼬맨틀 회차 번호 (자동 감지 실패 시 오늘의 회차 번호를 직접 입력하세요)",
        min_value=1,
        value=detected_puzzle,
        step=1,
    )

    if st.button("🚀 정답 찾기 시작!", type="primary", use_container_width=True):
        solver = PrecisionSemantleSolver(words, vectors, word_to_idx)
        current_word = "여행" if "여행" in solver.word_to_idx else str(solver.words[0])
        current_mode = "시작단어"

        status_box = st.status("탐색을 시작합니다...", expanded=True)
        log_placeholder = st.empty()
        logs: list[str] = []

        found = False
        for attempt in range(1, MAX_ATTEMPTS + 1):
            ok, sim_val, rank_val, rank_str = guess_via_api(
                session, int(puzzle_num), current_word
            )

            if not ok:
                solver.mark_tried(current_word)
                current_word, current_mode = solver.pick_next_word()
                continue

            logs.append(
                f"`[{attempt:2d}회]` **{current_word}** — 유사도: `{sim_val:.2f}` | 순위: {rank_str} | {current_mode}"
            )
            # 최신 15줄만 깔끔하게 표시
            log_placeholder.markdown("\n\n".join(reversed(logs[-15:])))

            if sim_val is not None and sim_val >= 99.99:
                status_box.update(
                    label=f"🎉 정답 발견! '{current_word}' ({attempt}회)",
                    state="complete",
                    expanded=False,
                )
                st.success(f"### 🎉 오늘의 정답은 **`{current_word}`** 입니다! ({attempt}회 만에 성공)")
                st.balloons()
                found = True
                break

            if sim_val is not None:
                solver.update(current_word, sim_val, rank_val)
            else:
                solver.mark_tried(current_word)

            current_word, current_mode = solver.pick_next_word()
            time.sleep(0.05)  # 서버 과부하 방지

        if not found:
            status_box.update(label="최대 시도 횟수에 도달했습니다.", state="error")
            st.warning(f"최대 시도 횟수({MAX_ATTEMPTS}회) 안에 정답을 찾지 못했습니다. 회차 번호가 정확한지 확인해 보세요.")

        with st.expander("전체 탐색 기록 보기"):
            st.markdown("\n\n".join(logs))


if __name__ == "__main__":
    main()