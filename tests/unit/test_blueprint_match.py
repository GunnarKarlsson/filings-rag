"""Blueprint template matching for retrieve."""

from filings_rag.retrieve.blueprint_match import match_blueprint_sections


def test_income_question_matches_fs_income() -> None:
    matched = match_blueprint_sections("What net income did Apple report?")
    assert "fs_income" in matched


def test_revenue_question_matches_fs_income() -> None:
    matched = match_blueprint_sections("What total revenue did Microsoft report?")
    assert "fs_income" in matched


def test_profit_question_matches_fs_income() -> None:
    matched = match_blueprint_sections(
        "What profit did Apple report, and what profit did Microsoft report?"
    )
    assert "fs_income" in matched


def test_lose_money_question_matches_fs_income() -> None:
    matched = match_blueprint_sections("Did Apple lose money in 2025")
    assert "fs_income" in matched


def test_earnings_question_matches_fs_income() -> None:
    matched = match_blueprint_sections("Did Apple's earnings increase year on year?")
    assert "fs_income" in matched


def test_beyond_income_still_matches_fs_income() -> None:
    matched = match_blueprint_sections("beyond income what stands out for apple?")
    assert "fs_income" in matched


def test_assets_question_matches_balance_sheet() -> None:
    matched = match_blueprint_sections("What total assets did Apple report?")
    assert "fs_balance_sheet" in matched


def test_risk_question_matches_item_1a() -> None:
    matched = match_blueprint_sections(
        "What risk factors did Microsoft highlight related to AI?"
    )
    assert "item_1a" in matched


def test_cash_flow_question_matches_fs_cash_flows() -> None:
    matched = match_blueprint_sections("What cash flow did Apple report?")
    assert "fs_cash_flows" in matched


def test_unrelated_question_matches_no_statement() -> None:
    matched = match_blueprint_sections("Who is the chief executive officer?")
    assert "fs_income" not in matched
    assert "fs_balance_sheet" not in matched
    assert "fs_cash_flows" not in matched
