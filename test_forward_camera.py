import numpy as np

from drone_sensor import CAM_TILT, R_bc_fwd, R_wc, c_x, c_y, in_image


def test_forward_camera_optical_axis_points_forward_and_down():
    z_c = np.array([0.0, 0.0, 1.0])                      
    axis_world = R_wc(0, 0, 0, R_bc=R_bc_fwd) @ z_c
    expected = np.array([np.cos(CAM_TILT), 0.0, -np.sin(CAM_TILT)])
    np.testing.assert_allclose(axis_world, expected, atol=1e-9)


def test_left_right_mirror_flip():
    x_c = np.array([1.0, 0.0, 0.0])                       
    right_world = R_wc(0, 0, 0, R_bc=R_bc_fwd) @ x_c
    expected = np.array([0.0, -1.0, 0.0])                
    np.testing.assert_allclose(right_world, expected, atol=1e-9)


def test_improper_rotation():
    np.testing.assert_allclose(np.linalg.det(R_bc_fwd), 1.0, atol=1e-9)
    np.testing.assert_allclose(R_bc_fwd.T @ R_bc_fwd, np.eye(3), atol=1e-9)


def test_nadir_default_unchanged():
    z_c = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(R_wc(0, 0, 0) @ z_c, [0.0, 0.0, -1.0], atol=1e-9)


def test_point_on_optical_axis_projects_to_principal_point():
    r = np.array([0.0, 0.0, 2.5])
    axis_world = np.array([np.cos(CAM_TILT), 0.0, -np.sin(CAM_TILT)])
    visible, u, v = in_image(r, 0, 0, 0, r + 3.0 * axis_world, R_bc=R_bc_fwd)
    assert visible
    np.testing.assert_allclose([u, v], [c_x, c_y], atol=1e-6)


def test_point_behind_drone_not_visible():
    r = np.array([0.0, 0.0, 2.5])
    visible, _, _ = in_image(r, 0, 0, 0, r + np.array([-3.0, 0.0, 0.0]), R_bc=R_bc_fwd)
    assert not visible


def test_hand_ahead_at_hand_height_visible_below_center():
    r = np.array([0.0, 0.0, 2.5])
    hand = np.array([3.0, 0.0, 1.3])
    visible, u, v = in_image(r, 0, 0, 0, hand, R_bc=R_bc_fwd)
    assert visible
    assert v > c_y            
    np.testing.assert_allclose(u, c_x, atol=1e-6)       
