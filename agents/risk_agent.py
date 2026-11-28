class RiskAgent:

    def analyze(self, probability, threshold):

        if probability >= 0.75:
            risk_level = "VERY HIGH"
            priority = "URGENT"

        elif probability >= threshold:
            risk_level = "HIGH"
            priority = "HIGH"

        elif probability >= 0.30:
            risk_level = "MEDIUM"
            priority = "MEDIUM"

        else:
            risk_level = "LOW"
            priority = "LOW"

        return {
            "probability": probability,
            "risk_level": risk_level,
            "priority": priority
        }