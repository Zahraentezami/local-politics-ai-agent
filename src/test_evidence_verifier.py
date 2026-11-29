import unittest
from evidence_verifier import EvidenceVerifier, passing, temporal_reason

ENTAIL={'entailment':.95,'neutral':.04,'contradiction':.01}
NEUTRAL={'entailment':.03,'neutral':.95,'contradiction':.02}
CONTRA={'entailment':.02,'neutral':.03,'contradiction':.95}


def item(text, claim):
    return {'E1':{'record':{'V13_SourceLink':'https://example.gov/report'},'text':text}}, {'claim':claim,'citations':[{'id':'E1','quote':text}]}


class Tests(unittest.TestCase):
    def test_supported_description(self):
        e,c=item('The Waterfront East Rapid Transit Line is a higher-order transit service that will operate along Toronto’s eastern waterfront.','The Waterfront East LRT is a higher-order transit service that will operate along Toronto’s eastern waterfront.')
        self.assertTrue(EvidenceVerifier(lambda *args:ENTAIL,2026)(c,e)['accepted'])

    def test_authentic_but_unrelated_quote_not_entailing_attendance(self):
        e,c=item('City Council requested staff to commence the preliminary design and engineering phase of the project.','City staff attended the Waterfront East LRT opening ceremony.')
        r=EvidenceVerifier(lambda *args:NEUTRAL,2026)(c,e)
        self.assertFalse(r['accepted']); self.assertEqual(r['reason'],'nli_not_entailed')

    def test_past_target_not_current_expected_date(self):
        e,c=item('Construction could begin shortly thereafter, and is targeted to be completed in 2011.','The project is expected to be completed by 2011.')
        r=EvidenceVerifier(lambda *args:ENTAIL,2026)(c,e)
        self.assertEqual(r['reason'],'unqualified_past_target')
        self.assertIsNone(temporal_reason('The project was originally targeted for completion in 2011.',2026))

    def test_current_status_needs_temporal_anchor(self):
        self.assertEqual(temporal_reason('The project is currently under design.',2026),'unanchored_current_status')
        self.assertIsNone(temporal_reason('As of March 2026, the project was under design.',2026))

    def test_missing_numeric_value(self):
        e,c=item('The project completed 30% design in 2023.','The project completed 60% design in 2023.')
        self.assertEqual(EvidenceVerifier(lambda *args:ENTAIL)(c,e)['reason'],'number_not_in_supporting_quote')

    def test_full_chunk_contradiction_rejected(self):
        quote='The project was expected to finish in 2030.'
        e,c=item(quote,quote)
        e['E1']['text'] += ' This target was subsequently withdrawn.'
        replies=iter([ENTAIL,CONTRA])
        self.assertFalse(EvidenceVerifier(lambda *args:next(replies))(c,e)['accepted'])

    def test_neutral_context_with_strong_quotation(self):
        quote='The Waterfront East Rapid Transit Line is a higher-order transit service that will operate along Toronto’s eastern waterfront.'
        e,c=item(quote,quote)
        e['E1']['text'] += ' Other plans are discussed in the following section.'
        actual_quote={'contradiction':.001343657379038632,'entailment':.9843913316726685,'neutral':.014264969155192375}
        actual_context={'contradiction':.00587781285867095,'entailment':.0025679338723421097,'neutral':.9915542006492615}
        r=EvidenceVerifier(lambda premise, claim:actual_quote if premise==quote else actual_context,2026)(c,e)
        self.assertTrue(r['accepted'])

    def test_local_context_contradiction_rejected_even_if_full_neutral(self):
        quote='The project was expected to finish in 2030.'
        e,c=item(quote,quote)
        e['E1']['text'] += ' This target was subsequently withdrawn. Many other unrelated plans are discussed.'
        r=EvidenceVerifier(lambda premise, claim:ENTAIL if premise==quote else NEUTRAL if premise==e['E1']['text'] else CONTRA)(c,e)
        self.assertFalse(r['accepted']); self.assertEqual(r['reason'],'nli_local_context_contradiction_or_invalid')

    def test_neutral_quote_never_rescued_by_context(self):
        quote='The board received an update about design.'
        e,c=item(quote,'City staff attended the opening ceremony.')
        e['E1']['text'] += ' Further discussion followed.'
        r=EvidenceVerifier(lambda premise,claim:NEUTRAL if premise==quote else ENTAIL)(c,e)
        self.assertFalse(r['accepted']); self.assertEqual(r['reason'],'nli_not_entailed')

    def test_nli_overlength_fails_closed(self):
        e,c=item('The project completed 30% design in 2023.','The project completed 30% design in 2023.')
        self.assertEqual(EvidenceVerifier(lambda *args:None)(c,e)['reason'],'nli_context_limit')

    def test_nli_invalid_scores_fail_closed(self):
        self.assertFalse(passing({'entailment':float('nan'),'neutral':0,'contradiction':0}))



if __name__=='__main__': unittest.main()
