class DecisionAgent:

    def decide(
        self,
        risk_result,
        retention_result
    ):

        risk_level = risk_result["risk_level"]

        if risk_level == "VERY HIGH":

            decision = (
                "Contact customer immediately "
                "with a personalized retention offer"
            )

        elif risk_level == "HIGH":

            decision = (
                "Add customer to high-priority "
                "retention campaign"
            )

        elif risk_level == "MEDIUM":

            decision = (
                "Monitor customer and provide "
                "preventive retention offers"
            )

        else:

            decision = (
                "No immediate retention intervention required"
            )

        return {
            "decision": decision,
            "priority": risk_result["priority"],
            "actions": retention_result["actions"]
        }