import numpy as np
import pybullet as p

from gym_pybullet_drones.navigation.sensors import RangeSensorArray


def test_front_ray_detects_box():
    client = p.connect(p.DIRECT)
    try:
        collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=(0.2, 0.2, 0.2),
            physicsClientId=client,
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision,
            basePosition=(1.0, 0.0, 1.0),
            physicsClientId=client,
        )
        sensor = RangeSensorArray()
        readings = sensor.read(
            client_id=client,
            position=np.array([0.0, 0.0, 1.0]),
            quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
        )

        assert readings[0] < 0.5
        assert readings[4] == 1.0
    finally:
        p.disconnect(client)


def test_sensor_readings_stay_normalized():
    client = p.connect(p.DIRECT)
    try:
        readings = RangeSensorArray().read(
            client_id=client,
            position=np.zeros(3),
            quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
        )

        assert np.all(readings >= 0.0)
        assert np.all(readings <= 1.0)
    finally:
        p.disconnect(client)
