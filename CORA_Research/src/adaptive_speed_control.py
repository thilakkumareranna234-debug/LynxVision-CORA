import math

def adaptive_speed_control(
    distance,
    uncertainty,
    measurement_age,
    movement_since_capture,
    processing_latency,
    current_speed,
    response_delay=0.2,
    deceleration=2.0,
    safety_margin=0.3,
    speed_limit=2.0,
    maximum_age=1.5
):

    values = [
        distance,
        uncertainty,
        measurement_age,
        movement_since_capture,
        processing_latency,
        current_speed,
        response_delay,
        deceleration,
        safety_margin,
        speed_limit,
        maximum_age
    ]

    if (
        any(not math.isfinite(x) for x in values)
        or any(x < 0 for x in values)
        or deceleration <= 0
    ):
        return {
            "decision": "STOP",
            "permitted_speed_mps": 0.0,
            "reason": "INVALID INPUT"
        }

    if measurement_age > maximum_age:
        return {
            "decision": "STOP",
            "permitted_speed_mps": 0.0,
            "reason": "STALE PERCEPTION"
        }

    clearance = max(
        0.0,
        distance
        - uncertainty
        - movement_since_capture
    )

    budget = max(
        0.0,
        clearance - safety_margin
    )

    total_delay = (
        processing_latency
        + response_delay
    )

    permitted_speed = max(
        0.0,
        math.sqrt(
            (deceleration * total_delay)**2
            + 2 * deceleration * budget
        )
        - deceleration * total_delay
    )

    permitted_speed = min(
        permitted_speed,
        speed_limit
    )

    immediate_stopping_distance = (
        current_speed * response_delay
        + current_speed**2 / (2 * deceleration)
        + safety_margin
    )

    if (
        permitted_speed <= 1e-9
        or clearance <= immediate_stopping_distance
    ):

        decision = "STOP"
        commanded_speed = 0.0
        reason = "INSUFFICIENT STOPPING CLEARANCE"

    elif current_speed > permitted_speed:

        decision = "REDUCE SPEED"
        commanded_speed = permitted_speed
        reason = "COMPUTATION OR CLEARANCE LIMIT"

    else:

        decision = "CONTINUE"
        commanded_speed = current_speed
        reason = "WITHIN COMPUTED SPEED LIMIT"

    return {
        "estimated_distance_m": round(distance, 3),
        "uncertainty_m": round(uncertainty, 3),
        "measurement_age_s": measurement_age,
        "processing_latency_s": processing_latency,
        "future_delay_s": round(total_delay, 3),
        "conservative_clearance_m": round(clearance, 3),
        "stopping_budget_m": round(budget, 3),
        "current_speed_mps": current_speed,
        "permitted_speed_mps": round(permitted_speed, 3),
        "permitted_speed_kmph": round(
            permitted_speed * 3.6, 3
        ),
        "commanded_speed_mps": round(commanded_speed, 3),
        "decision": decision,
        "reason": reason
    }


if __name__ == "__main__":

    scenarios = [
        ("FAST PROCESSOR",
         3.0, 0.936, 0.3, 0.3, 0.1, 1.5),

        ("MODERATE PROCESSOR",
         3.0, 0.936, 0.3, 0.3, 0.5, 1.5),

        ("SLOW PROCESSOR",
         3.0, 0.936, 0.3, 0.3, 1.0, 1.5),

        ("HIGH DEPTH UNCERTAINTY",
         3.0, 1.5, 0.3, 0.3, 0.5, 1.5),

        ("CLOSE OBSTACLE",
         1.2, 0.936, 0.3, 0.3, 0.5, 1.0),

        ("STALE CAMERA MEASUREMENT",
         4.0, 0.936, 2.0, 1.0, 1.0, 1.0)
    ]

    results = []

    for name, *args in scenarios:

        result = adaptive_speed_control(*args)

        results.append(result)

        print("\nSCENARIO:", name)

        for key, value in result.items():
            print(key, ":", value)

    assert (
        results[0]["permitted_speed_mps"]
        > results[1]["permitted_speed_mps"]
        > results[2]["permitted_speed_mps"]
    )

    assert results[4]["decision"] == "STOP"
    assert results[5]["decision"] == "STOP"

    print("\nALL INITIAL TESTS PASSED")

    print(
        "CORA HARDWARE AWARE SPEED CONTROL COMPLETE"
    )

