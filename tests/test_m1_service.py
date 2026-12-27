"""CLI compatibility after moving the workflow into the service package."""

from app.services.workflow import AutoPaperWorkflow
from app.cli import AutoPaperWorkflow as CliWorkflow


class Stage:
    def __init__(self, result):
        self.result = result

    def run(self, *_args, **_kwargs):
        return self.result


def test_service_and_cli_share_one_workflow_implementation():
    workflow = AutoPaperWorkflow(
        query_understanding=Stage({"query": "kiwi research"}),
        query_decomposition=Stage({"sub_queries": []}),
        search_agent=Stage({"papers": [{"paper_id": "arxiv:2401.12345", "title": "Kiwi paper"}]}),
        ranking_agent=Stage({"papers": [{"paper_id": "arxiv:2401.12345", "title": "Kiwi paper"}]}),
        enable_citation_tracking=False,
    )
    result = workflow.run("kiwi research")
    assert CliWorkflow is AutoPaperWorkflow
    assert result["status"] == "completed"
    assert result["stages"]["ranking_agent"]["result"]["papers"][0]["paper_id"] == "arxiv:2401.12345"
    assert "literature_database" not in result["stages"]
