def get_recovery_action(failure_reason, payment_method):

    if failure_reason == "Bank Declined":
        return "Retry using alternate payment method"

    elif failure_reason == "Timeout":
        return "Retry transaction after short delay"

    elif failure_reason == "Technical Error":
        return "Retry using alternate payment route"

    elif failure_reason == "Authentication Failed":
        return "Request customer authentication again"

    elif failure_reason == "Payment Limit Exceeded":
        return "Suggest alternate payment method"

    elif failure_reason == "Insufficient Balance":
        return "Suggest another payment method"

    else:
        return "Review transaction manually"


def calculate_recovery_probability(
    failure_probability,
    failure_reason
):

    probability = 1 - failure_probability

    if failure_reason in [
        "Bank Declined",
        "Timeout",
        "Technical Error"
    ]:
        probability += 0.15

    elif failure_reason == "Insufficient Balance":
        probability -= 0.20

    return max(0, min(1, probability))


def calculate_potential_recovery(
    amount,
    recovery_probability
):

    return amount * recovery_probability