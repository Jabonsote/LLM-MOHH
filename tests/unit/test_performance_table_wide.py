from mohh.analysis.pof.performance_table import (
    IndicatorRun,
    performance_table,
    render_latex,
)


def test_wide_latex_table_uses_landscape_without_changing_cells() -> None:
    runs = [
        IndicatorRun("P1", 2, 105, f"GE-{index}", "HV", (0.5, 0.6))
        for index in range(9)
    ]

    latex = render_latex(performance_table(runs, "HV"), "caption", "tab:wide")

    assert "\\begin{landscape}" in latex
    assert "\\end{landscape}" in latex
    assert "\\begin{longtable}{|p{4.2cm}|c|c|p{1.85cm}|" in latex
    assert "\\parbox{1.65cm}" in latex
    assert "5.500e-01" in latex
