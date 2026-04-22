import json
from pathlib import Path
from typing import Dict, Any, List

class RuleEngine:
    def __init__(self, rules_path: str):
        self.rules = json.loads(Path(rules_path).read_text())

    def _check_condition(self, fact_value, operator, value):
        if operator == "equals":
            return fact_value == value
        if operator == "not_equals":
            return fact_value != value
        if operator == "greater_than":
            return fact_value > value
        if operator == "after":
            return fact_value > value
        return False

    def evaluate(self, facts: Dict[str, Any]) -> List[Dict[str, Any]]:
        violations = []
        for rule in self.rules:
            conds = rule["conditions"]["all"]
            ok = True
            for c in conds:
                fact_name = c["fact"]
                operator = c["operator"]
                value = c["value"]
                if fact_name not in facts:
                    ok = False
                    break
                if not self._check_condition(facts[fact_name], operator, value):
                    ok = False
                    break
            if ok:
                violations.append(rule)
        return violations
