"""Offline control-flow tests using synthetic passages and mocked QA predictions.
"""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

# Allow offline testing of deterministic logic without downloaded model packages.
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    m = types.ModuleType('sentence_transformers'); m.SentenceTransformer = object
    sys.modules['sentence_transformers'] = m
import search_engine as a

Q = 'What design percentage was completed for WELRT in November 2023?'
TEXT = 'In November 2023, WELRT completed 30% design.'


def record(text=TEXT, score=.75, uid='1'):
    return {'chunk_text':text,'semantic_score':score,'retrieval_score':score+.03,
        'rerank_bonus':.03,'chunk_id':uid,'document_id':uid,'V04_Title':'Test source',
        'V13_SourceLink':'https://example.org/test','normalized_date':'2023-11-01'}


def reader(span, score=.9):
    def predict(**kw):
        if not span: return {'answer':'','score':score,'start':0,'end':0}
        start=kw['context'].index(span)
        return {'answer':span,'score':score,'start':start,'end':start+len(span)}
    return predict


class AnswerabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.s=a.Settings(index_dir=Path(self.tmp.name),reference_date='2026-11-26',enable_query_log=True)

    def test_supported_span(self):
        part=a.evaluate_part(Q,[record()],self.s,reader('30%'))
        self.assertEqual(part['accepted'][0]['span'],'30%')
        self.assertIn('https://example.org/test',a.render_part(part,self.s))

    def test_high_similarity_no_answer(self):
        part=a.evaluate_part(Q,[record()],self.s,reader(''))
        self.assertFalse(part['accepted']); self.assertEqual(part['checks'][0]['reason'],'qa_no_answer')

    def test_below_semantic(self):
        part=a.evaluate_part(Q,[record(score=.15)],self.s,reader('30%'))
        self.assertEqual(part['reason'],'below_relevance_threshold')

    def test_below_qa(self):
        part=a.evaluate_part(Q,[record()],self.s,reader('30%',.05))
        self.assertEqual(part['checks'][0]['reason'],'below_qa_threshold')

    def test_wrong_project_same_sentence(self):
        text='The WELRT was discussed. In November 2023, Transit City completed 30% design.'
        part=a.evaluate_part(Q,[record(text)],self.s,reader('30%'))
        self.assertFalse(part['accepted'])

    def test_wrong_year(self):
        part=a.evaluate_part(Q,[record(TEXT.replace('2023','2022'))],self.s,reader('30%'))
        self.assertEqual(part['checks'][0]['reason'],'requested_year_missing')

    def test_proposal_not_confirmed(self):
        q='What is the confirmed date when WELRT will open to passengers?'
        part=a.evaluate_part(q,[record('WELRT is expected to open to passengers in 2028.')],self.s,reader('2028'))
        self.assertEqual(part['checks'][0]['reason'],'certainty_not_supported')

    def test_no_wrong_answer_type(self):
        q='How much funding did Council approve for WELRT in November 2023?'
        part=a.evaluate_part(q,[record('In November 2023 Council approved WELRT funding for design.')],self.s,reader('design'))
        self.assertEqual(part['checks'][0]['reason'],'expected_money_span_missing')

    def test_timeline(self):
        e=[record('In November 2023, WELRT completed 30% design.',uid='1'),
           record('WELRT design work is underway in November 2026.',uid='2'),
           record('WELRT construction is scheduled for June 2027.',uid='3'),
           record('WELRT work is underway.',uid='4')]
        part=a.evaluate_part('How has WELRT developed over time?',e,self.s)
        self.assertEqual([x['group'] for x in part['accepted']],['PAST','PRESENT / CURRENT PERIOD','FUTURE / SCHEDULED'])
        self.assertEqual(a.render_part(part,self.s).count('https://example.org/test'),3)

    def test_development_process_colloquial_alias(self):
        q="what's the Waterfront LRT development process like?"
        self.assertEqual(a.classify_query_intent(q), 'timeline')
        part=a.evaluate_part(q,[record('In November 2023, WELRT completed 30% design.')],self.s)
        self.assertTrue(part['accepted'])
        self.assertIn('Project timeline',a.render_part(part,self.s))

    def test_current_stage_rejects_three_observed_false_spans(self):
        q="what's the current stage of Waterfront LRT east?"
        self.assertEqual(a.classify_query_intent(q),'status')
        records=[record('Waterfront East LRT (WELRT) Project Update The WELRT design is comprised of three segments (See Attachment 2 – Figure 1).',uid='1'),
                 record('The next phase, phase 2, of construction is ready to begin and involves the construction of the realigned Parliament Street and the extension of Queens Quay East.',uid='2'),
                 record('Advancing City Priority Transit Expansion Projects – Eglinton East LRT and Waterfront East LRT (May 25, 2022) TTC Board Reports Waterfront Transit Network Expansion.',uid='3')]
        part=a.evaluate_part(q,records,self.s)
        self.assertFalse(part['accepted'])

    def test_current_stage_retains_qualified_status(self):
        q="what's the current stage of Waterfront LRT east?"
        r=record('Queens Quay East is the future corridor for the Waterfront East Light Rail Transit (LRT). Construction timelines for the full LRT project are undetermined and pending funding. The next phase, phase 2, of construction is ready to begin and involves the construction of the realigned Parliament Street and the extension of Queens Quay East.')
        r['normalized_date']='2026-03-16'
        part=a.evaluate_part(q,[r],self.s)
        self.assertEqual(len(part['accepted']),1)
        answer=a.render_part(part,self.s)
        self.assertIn('undetermined and pending funding',answer)
        self.assertIn('2026-03-16',answer)
        self.assertNotIn('phase 2',answer)
        self.assertNotIn('Extracted answer',answer)

    def test_development_phase_routes_status(self):
        q = "What is the development phase of the Waterfront East LRT?"
        self.assertEqual(a.classify_query_intent(q), "status")
        r = record("In February 2025, City staff reported progress on the 60% design for Segments 2 and 3 of the Waterfront East LRT.")
        part = a.evaluate_part(q, [r], self.s)
        self.assertTrue(part["accepted"])
        self.assertIn("60% design", a.render_part(part, self.s))

    def test_semantic_fallback_is_narrow_and_propagated(self):
        import numpy as np
        class FakeModel:
            def encode(self, texts, **kwargs):
                return np.array([[1., 0.]] * 4 + [[0., 1.]] * 3)
        model = FakeModel()
        q = "What is happening with the WELRT?"
        self.assertEqual(a.classify_query_intent(q, model=model), "status")
        self.assertNotIn(a.classify_query_intent("Who attended the WELRT opening ceremony?", model=model), {"status", "timeline"})
        with patch.object(a, "retrieve_evidence", return_value=("status", [record()])):
            result = a.search(q, model, None, None, self.s)
        self.assertEqual(result["intent"], "status")
        self.assertEqual(result["status"], a.SUPPORTED)

    def test_citation_update_matches_version_not_event(self):
        item = json.loads(Path(a.__file__).with_name("source_date_metadata.json").read_text())[0]
        r = record("In July 2025, Council provided funding and direction for WELRT enabling works.")
        r.update(V13_SourceLink=item["source_url"], normalized_text_hash=item["normalized_text_hash"], normalized_date="2021-12-10")
        other = dict(r, normalized_text_hash="another-version")
        a.enrich_source_dates([r, other])
        self.assertEqual(a.get_citation_year(r), "2025")
        self.assertEqual(a.get_citation_year(other), "2021")
        self.assertEqual(r["normalized_date"], "2021-12-10")
        self.assertEqual(a.date_interval(r["chunk_text"])[2], "July 2025")

    def test_broad_retrieval_keeps_more_chunks_from_same_document(self):
        import numpy as np
        class Model:
            def encode(self, texts, **kwargs): return np.array([[1., 0.]])
        class Index:
            def search(self, vector, k): return np.array([[.8]*k]), np.array([list(range(k))])
        rows = [record(f"In November {2020+i}, WELRT completed 30% design.", uid=str(i)) for i in range(5)]
        for r in rows: r["document_id"] = "same"
        intent, evidence = a.retrieve_evidence("How has WELRT developed over time?", Model(), Index(), rows, self.s)
        self.assertEqual(intent, "timeline")
        self.assertEqual(len(evidence), 5)

    def test_quarter_plan_is_not_current_in_november(self):
        passage = "City staff will report back in Q1 2026 on WELRT design."
        event = a.timeline_event("How has WELRT developed over time?", passage, record(passage), self.s)
        self.assertEqual(event["group"], "PAST")
        self.assertIn("completion not established", event["note"])

    def test_timeline_cap_retains_future_event(self):
        self.s.max_timeline_events = 3
        rows = [record(f"In November {y}, WELRT completed 30% design.", uid=str(y)) for y in (2020,2021,2022,2023)]
        rows += [record("WELRT construction is scheduled for June 2027.", uid="future")]
        part = a.evaluate_part("How has WELRT developed over time?", rows, self.s)
        self.assertEqual(len(part["accepted"]),3)
        self.assertEqual(part["accepted"][-1]["group"],"FUTURE / SCHEDULED")

    def test_budget_paraphrases_use_approval_not_qa(self):
        text = "City Council has previously approved funding of $135.3 million to advance the WELRT project."
        for q in ("What's the budget allocated for waterfront east lrt?", "How much funding did City Council approve for the Waterfront East LRT?"):
            with self.subTest(q=q):
                self.assertEqual(a.classify_query_intent(q), "financial")
                with patch.object(a, "qa_prediction", side_effect=AssertionError("financial path should not call QA")):
                    part = a.evaluate_part(q, [record(text)], self.s)
                self.assertEqual(part["accepted"][0]["span"], "$135.3 million")
                self.assertEqual(part["accepted"][0]["financial_type"], "approved")
                self.assertIn("current total construction budget", a.render_part(part,self.s))

    def test_financial_rejects_nonapproval_and_unrelated_money(self):
        q = "What's the budget allocated for WELRT?"
        for text in (
            "Council proposed funding of $135 million for WELRT.",
            "Council has not approved funding of $135 million for WELRT.",
            "Council committed $3 billion for WELRT.",
            "The estimated cost of WELRT is $2.57 billion.",
            "Council approved $100 million for Eglinton East LRT while WELRT was discussed.",
            "WELRT was discussed and Council approved $100 million for a park.",
            "Council approved funding of $3 billion nationally for transit including WELRT.",
            "Council approved funding of $100 million and $50 million for WELRT.",
            "Council approved the design for WELRT; the budget was $135 million.",
        ):
            with self.subTest(text=text):
                self.assertFalse(a.evaluate_part(q,[record(text)],self.s)["accepted"])

    def test_financial_explicit_categories(self):
        cases = [("What is the estimated cost of WELRT?", "The estimated cost of WELRT is $2.57 billion.", "estimated"),
                 ("How much funding was committed for WELRT?", "The governments committed $3-billion to fund the WELRT project.", "committed"),
                 ("How much was spent on WELRT?", "The City spent $39.3 million on WELRT.", "spent")]
        for q,text,kind in cases:
            with self.subTest(q=q):
                part=a.evaluate_part(q,[record(text)],self.s)
                self.assertEqual(part["accepted"][0]["financial_type"],kind)

    def test_financial_date_total_purpose_and_semantic_gate(self):
        text = "City Council has previously approved funding of $135.3 million to advance the WELRT project."
        for q in ("What is the total construction budget for WELRT?", "How much funding did Council approve for WELRT in 2024?", "What is the current budget for WELRT?", "How much funding did the Province approve for WELRT?"):
            with self.subTest(q=q):
                self.assertFalse(a.evaluate_part(q,[record(text)],self.s)["accepted"])
        self.assertFalse(a.evaluate_part("What is the budget for WELRT?",[record(text,score=.1)],self.s)["accepted"])

    def test_financial_dedup_shorthand(self):
        r1=record("City Council has previously approved funding of $135.3 million to advance the WELRT project.")
        r2=record("To date, City Council has approved $135.3M for the WELRT.",uid="2")
        p=a.evaluate_part("What is the budget allocated for WELRT?",[r1,r2],self.s)
        self.assertEqual(len(p["accepted"]),1)

    def test_financial_intent_does_not_capture_other_questions(self):
        for q in ("Who won the 2018 FIFA World Cup?", "Who approved funding for WELRT?", "What was the first-day ticket price for WELRT?", "What is the funding source for WELRT?"):
            self.assertNotEqual(a.classify_query_intent(q),"financial")

    def test_financial_multiple_explicit_types_partial(self):
        q="What is the approved budget and estimated cost of WELRT?"
        p=a.evaluate_part(q,[record("City Council approved funding of $135.3 million for WELRT.")],self.s)
        result=a.assemble_result(q,[p],[],self.s)
        self.assertEqual(result["status"],a.PARTIAL)
        self.assertIn("estimated cost",result["answer"])

    def test_normal_render_has_citations_without_internal_phrases(self):
        part=a.evaluate_part(Q,[record()],self.s,reader('30%'))
        answer=a.render_part(part,self.s)
        self.assertIn('30% design',answer)
        self.assertIn('https://example.org/test',answer)
        self.assertNotIn('answerability checks',answer)
        self.assertNotIn('Extracted answer',answer)
        self.assertNotIn('Source passage',answer)

    def test_partial_and_logging(self):
        q=Q[:-1]+', and who attended WELRT opening ceremony?'
        def fake_retrieve(question,*args): return 'general',[record()] if 'design' in question else []
        with patch.object(a,'retrieve_evidence',side_effect=fake_retrieve):
            result=a.search(q,None,None,None,self.s,reader('30%'))
        self.assertEqual(result['status'],a.PARTIAL)
        log=json.loads((self.s.index_dir/'candidate_voids.jsonl').read_text())
        self.assertEqual(log['void_reasons'],['no_retrievable_evidence'])
        self.assertTrue((self.s.index_dir/'agent_query_log.jsonl').exists())

    def test_disabled_logging(self):
        self.s.enable_query_log=False
        with patch.object(a,'retrieve_evidence',return_value=('general',[])):
            result=a.search(Q,None,None,None,self.s)
        self.assertEqual(result['status'],a.INSUFFICIENT)
        self.assertFalse((self.s.index_dir/'candidate_voids.jsonl').exists())
        self.assertNotIn('has been logged',result['answer'])

    def test_missing_source_url(self):
        r=record();r['V13_SourceLink']=''
        self.assertFalse(a.evaluate_part(Q,[r],self.s,reader('30%'))['accepted'])

    def test_fail_closed_on_qa_error(self):
        def fail(**kw): raise RuntimeError('model unavailable')
        with self.assertRaises(RuntimeError): a.evaluate_part(Q,[record()],self.s,fail)

if __name__=='__main__': unittest.main(verbosity=2)
