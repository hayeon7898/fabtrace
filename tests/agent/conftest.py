"""도구 테스트용 가상 팹. 예측은 정답 패턴을 그대로 쓰는 가짜 예측기라 분류기 없이 CI에서 돈다."""

import pandas as pd
import pytest

from fabtrace.agent.tools import Toolkit
from fabtrace.sim.inject import build_wafers, ground_truth


@pytest.fixture(scope="session")
def s1_run(genealogy, fab, s1):
    counts = {"none": 11000, "Edge-Ring": 800, "Edge-Loc": 400, "Center": 350, "Loc": 300}
    labels = [c for c, n in counts.items() for _ in range(n)]
    pool = pd.DataFrame({"label": labels}, index=range(len(labels)))
    wafers = build_wafers(genealogy, s1, fab, pool, seed=42)
    gt = ground_truth(s1, fab, wafers, 42, genealogy)
    preds = wafers[["wafer_id"]].assign(pred_pattern=wafers["true_pattern"])
    return wafers, gt, preds


@pytest.fixture
def kit(s1_run, genealogy, fab):
    """테스트마다 새 저장소. 이력과 예측은 세션에서 공유하므로 수정하지 말 것."""
    return Toolkit(s1_run[2], genealogy, fab.start_date)
