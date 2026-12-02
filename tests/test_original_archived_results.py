import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from verify_package import run_checks
import pytest
DATA=Path(__file__).resolve().parents[1]/"reproducibility_code"/"foods_bart_outputs"/"model_data_1990_2025.csv"

def test_archived_table_results():
    if not DATA.exists():
        pytest.skip("Archived research dataset/results are deliberately absent from code-only release")
    r=run_checks()
    assert r['status']=='PASS_ARCHIVED_OUTPUTS'
    assert r['checks']['forecast']['all_p_ge_0.05']
    assert abs(r['checks']['linear_VAR1_TCI_percent']-33.43815)<.00001
