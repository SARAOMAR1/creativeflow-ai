from workflow.routing import route_after_review


def test_refine_routes_to_refinement_node():
    assert route_after_review({"review_action": "refine"}) == "refine_prompts"


def test_generate_routes_to_image_generation_node():
    assert route_after_review({"review_action": "generate"}) == "generate_images"


def test_unknown_action_ends_safely():
    assert route_after_review({"review_action": "unexpected"}) == "end"
