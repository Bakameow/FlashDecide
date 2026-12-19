"""Offline option editing with a pack-defined set of independently usable clauses."""
from flashdecide_protocol import RevisionProposal


class ClauseReflection:
    """Rank clauses by coverage of distinct misordered examples for the same option.

    Samples influence ranking only. Only literal pack strings can enter the text.
    A rejected addition is skipped for the same parent on restart.
    """

    def __init__(self, schema, clauses, wal):
        if not clauses or not set(clauses).issubset(schema.option_keys):
            raise ValueError("Expected clauses for known options")
        self.calls = 0
        self.crossovers = 0
        self.wal = wal
        self.clauses = {}
        self.last_edits = {}
        for key, rows in clauses.items():
            if not isinstance(rows, list) or not rows:
                raise ValueError("Expected a nonempty list of clauses")
            self.clauses[key] = []
            for row in rows:
                text = row["text"]
                terms = row.get("terms", [])
                if not isinstance(text, str) or not text.strip() or not isinstance(terms, list):
                    raise ValueError("Expected clause text and a list of terms")
                if any(not isinstance(t, str) or not t.strip() for t in terms):
                    raise ValueError("Expected nonempty string terms")
                self.clauses[key].append((text, tuple(t.casefold() for t in terms)))

    def diagnose_and_revise(self, current_schema, violation_pairs, batch_stats, retry_feedback=None):
        self.calls += 1
        parent = current_schema.content_fingerprint()
        tried = {(key, text) for r in self.wal.load() if r.stage == "step4_revision"
                 and r.payload.get("clause_parent") == parent
                 for key, text in r.payload.get("clause_edits", {}).items()}
        evidence = {s.sample_id: s for p in violation_pairs for s in (p.pos_sample, p.neg_sample)}
        descriptions = dict(current_schema.option_descriptions)
        self.last_edits = {}
        for key, rows in self.clauses.items():
            texts = [s.text.casefold() for s in evidence.values() if s.label == key]
            options = [(sum(any(t in sample for t in terms) for sample in texts), -i, phrase)
                       for i, (phrase, terms) in enumerate(rows)
                       if (key, phrase) not in tried and phrase not in descriptions[key]]
            if options:
                phrase = max(options)[2]
                descriptions[key] += phrase
                self.last_edits[key] = phrase
        revised = current_schema.with_revision(option_descriptions=descriptions)
        return RevisionProposal((), revised)

    def crossover(self, parent_a, parent_b, parent_a_scores, parent_b_scores, retry_feedback=None):
        """Append at most one clause per key that is present only in parent B."""
        self.calls += 1
        self.crossovers += 1
        self.last_edits = {}
        descriptions = dict(parent_a.option_descriptions)
        for key, rows in self.clauses.items():
            for phrase, _ in rows:
                if phrase in parent_b.option_descriptions[key] and phrase not in descriptions[key]:
                    descriptions[key] += phrase
                    self.last_edits[key] = phrase
                    break
        return RevisionProposal((), parent_a.with_revision(option_descriptions=descriptions))

    def usage_summary(self):
        return {"calls": self.calls, "crossovers": self.crossovers, "total_tokens": 0}
