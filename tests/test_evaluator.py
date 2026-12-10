"""Unit tests for the extraction evaluation engine and reporting pipeline."""

from pathlib import Path
from src.data.loader import CUADLoader
from src.evaluation.evaluator import ExtractionEvaluator
from src.extraction.baseline import RuleBasedBaselineExtractor


def test_evaluator_end_to_end(mini_squad_file: Path, tmp_path: Path):
    loader = CUADLoader()
    docs = loader.parse_squad_json(mini_squad_file)

    extractor = RuleBasedBaselineExtractor()
    evaluator = ExtractionEvaluator(
        extractor=extractor,
        iou_threshold=0.5,
        max_error_examples=5,
    )

    target_categories = ["Parties", "Agreement Date", "Governing Law", "Liquidated Damages"]
    report = evaluator.evaluate_documents(docs, target_categories)

    assert report.total_documents_evaluated == 2
    assert len(report.categories) == 4

    # Agreement Date was in contract 1
    m_date = report.categories["Agreement Date"]
    assert m_date.true_positives >= 1
    assert m_date.precision > 0.0

    # Macro & micro metrics are computed
    assert report.aggregate_metrics.total_categories_evaluated == 4
    assert 0.0 <= report.aggregate_metrics.macro_f1 <= 1.0
    assert 0.0 <= report.aggregate_metrics.micro_f1 <= 1.0

    # Error examples exist in report structure
    assert "Agreement Date" in report.error_examples
    assert "Liquidated Damages" in report.error_examples

    # Test saving reports to disk
    paths = evaluator.save_reports(report, output_dir=tmp_path, prefix="test_run")
    assert paths["json_report"].is_file()
    assert paths["csv_summary"].is_file()
    assert paths["error_examples"].is_file()

    # Validate CSV content
    with open(paths["csv_summary"], "r", encoding="utf-8") as f:
        csv_text = f.read()
        assert "Category,Precision,Recall,F1-Score" in csv_text
        assert "Agreement Date" in csv_text
        assert "--- MACRO AVERAGE ---" in csv_text
        assert "--- MICRO AVERAGE ---" in csv_text


def test_evaluator_presence_and_span_matching():
    from src.data.schema import ClauseAnnotation, ContractDocument, EvidenceSpan
    from src.extraction.interface import BaseExtractor
    from src.extraction.schema import ExtractionResult, ExtractionStatus

    class StubExtractor(BaseExtractor):
        def __init__(self, responses):
            self.responses = responses

        def extract(
            self,
            contract_text: str,
            category_name: str,
            category_description: str,
            source_document_identifier=None,
        ) -> ExtractionResult:
            return self.responses[(source_document_identifier, category_name)]

    doc = ContractDocument(
        id="DOC_1",
        title="DOC_1",
        text=(
            "This Agreement is dated 9th day of October, 2001. "
            "Supplier shall maintain commercial general liability insurance at all times. "
            "This Agreement shall be governed and construed according to the laws of the State of Kansas."
        ),
        annotations={
            "Insurance": ClauseAnnotation(
                contract_id="DOC_1",
                category_name="Insurance",
                is_present=True,
                answers=["Supplier shall maintain commercial general liability insurance at all times."],
                evidence_spans=[
                    EvidenceSpan(
                        text="Supplier shall maintain commercial general liability insurance at all times.",
                        start_char=51,
                        end_char=126,
                    )
                ],
            ),
            "Governing Law": ClauseAnnotation(
                contract_id="DOC_1",
                category_name="Governing Law",
                is_present=True,
                answers=["This Agreement shall be governed and construed according to the laws of the State of Kansas."],
            ),
            "Agreement Date": ClauseAnnotation(
                contract_id="DOC_1",
                category_name="Agreement Date",
                is_present=True,
                answers=["9th day of October, 2001"],
            ),
        },
    )

    # 1. Valid evidence for "Yes", valid short state "Kansas", and wrong date "October 1, 2001"
    stub = StubExtractor({
        ("DOC_1", "Insurance"): ExtractionResult(
            category="Insurance",
            extracted_value="Yes",
            clause_text="Supplier shall maintain commercial general liability insurance",
            evidence=["maintain commercial general liability insurance"],
            confidence=0.8,
            status=ExtractionStatus.FOUND,
        ),
        ("DOC_1", "Governing Law"): ExtractionResult(
            category="Governing Law",
            extracted_value="Kansas",
            clause_text="laws of the State of Kansas",
            evidence=["laws of the State of Kansas"],
            confidence=0.85,
            status=ExtractionStatus.FOUND,
        ),
        ("DOC_1", "Agreement Date"): ExtractionResult(
            category="Agreement Date",
            extracted_value="October 1, 2001",
            clause_text="October 1, 2001",
            evidence=["October 1, 2001"],
            confidence=0.85,
            status=ExtractionStatus.FOUND,
        ),
    })

    evaluator = ExtractionEvaluator(extractor=stub)
    report = evaluator.evaluate_documents({"DOC_1": doc}, ["Insurance", "Governing Law", "Agreement Date"])

    assert report.categories["Insurance"].true_positives == 1
    assert report.categories["Insurance"].f1 == 1.0
    assert report.categories["Governing Law"].true_positives == 1
    assert report.categories["Governing Law"].f1 == 1.0
    assert report.categories["Agreement Date"].true_positives == 0
    assert report.categories["Agreement Date"].false_positives == 1

    # 2. "Yes" with WRONG/unrelated evidence must NOT count as a true positive
    wrong_stub = StubExtractor({
        ("DOC_1", "Insurance"): ExtractionResult(
            category="Insurance",
            extracted_value="Yes",
            clause_text="This Agreement is dated 9th day of October, 2001.",
            evidence=["dated 9th day of October"],
            confidence=0.8,
            status=ExtractionStatus.FOUND,
        ),
        ("DOC_1", "Governing Law"): ExtractionResult(
            category="Governing Law",
            extracted_value="California",
            clause_text="organized under the laws of California",
            evidence=["laws of California"],
            confidence=0.85,
            status=ExtractionStatus.FOUND,
        ),
    })
    wrong_eval = ExtractionEvaluator(extractor=wrong_stub)
    wrong_report = wrong_eval.evaluate_documents({"DOC_1": doc}, ["Insurance", "Governing Law"])
    assert wrong_report.categories["Insurance"].true_positives == 0
    assert wrong_report.categories["Insurance"].false_positives == 1
    assert wrong_report.categories["Governing Law"].true_positives == 0
    assert wrong_report.categories["Governing Law"].false_positives == 1


