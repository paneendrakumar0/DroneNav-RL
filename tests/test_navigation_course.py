import numpy as np

from gym_pybullet_drones.navigation.course import CourseConfig, generate_course


def test_course_generation_is_reproducible():
    first = generate_course(np.random.default_rng(7))
    second = generate_course(np.random.default_rng(7))

    assert first == second


def test_course_keeps_endpoints_clear():
    config = CourseConfig(obstacle_count=8)
    course = generate_course(np.random.default_rng(13), config)

    for obstacle in course.obstacles:
        for endpoint in (course.start, course.goal):
            dx = abs(obstacle.center[0] - endpoint[0])
            dy = abs(obstacle.center[1] - endpoint[1])
            assert (
                dx > obstacle.half_extents[0] + config.endpoint_clearance
                or dy > obstacle.half_extents[1] + config.endpoint_clearance
            )
