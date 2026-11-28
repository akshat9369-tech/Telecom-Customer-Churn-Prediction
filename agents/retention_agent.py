class RetentionAgent:

    def recommend(self, customer):

        reasons = []
        actions = []

        if customer["Contract"] == "Month-to-month":

            reasons.append(
                "Customer is using a month-to-month contract"
            )

            actions.append(
                "Offer a discounted one-year or two-year contract"
            )

        if customer["tenure"] <= 12:

            reasons.append(
                "Customer has low tenure"
            )

            actions.append(
                "Provide an early-stage loyalty benefit"
            )

        if customer["InternetService"] == "Fiber optic":

            reasons.append(
                "Customer uses fiber optic internet"
            )

            actions.append(
                "Check service quality and offer a fiber service review"
            )

        if customer["OnlineSecurity"] == "No":

            reasons.append(
                "Customer does not use Online Security"
            )

            actions.append(
                "Offer an Online Security trial"
            )

        if customer["TechSupport"] == "No":

            reasons.append(
                "Customer does not use Tech Support"
            )

            actions.append(
                "Offer free or discounted Tech Support"
            )

        if customer["PaymentMethod"] == "Electronic check":

            reasons.append(
                "Customer uses electronic check payment"
            )

            actions.append(
                "Encourage automatic bank or card payment"
            )

        if customer["MonthlyCharges"] >= 80:

            reasons.append(
                "Customer has high monthly charges"
            )

            actions.append(
                "Review the current plan and offer a personalized discount"
            )

        if len(reasons) == 0:

            reasons.append(
                "No major predefined churn risk factor detected"
            )

        if len(actions) == 0:

            actions.append(
                "Continue normal customer engagement"
            )

        return {
            "reasons": reasons,
            "actions": actions
        }