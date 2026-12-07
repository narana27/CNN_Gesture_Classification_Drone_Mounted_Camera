import numpy as np

CAM_TILT = np.radians(15) 

def R_z(psi):
    """
    Rotation matrix about the z-axis.
    """
    return np.array([
        [np.cos(psi), -np.sin(psi), 0],
        [np.sin(psi),  np.cos(psi), 0],
        [0, 0, 1]
    ])


def R_x(phi):
    """
    Rotation matrix about the x-axis.
    """
    return np.array([
        [1, 0, 0],
        [0, np.cos(phi), -np.sin(phi)],
        [0, np.sin(phi),  np.cos(phi)]
    ])


def R_y(theta):
    """
    Rotation matrix about the y-axis.
    """
    return np.array([
        [np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)]
    ])


def R_wb(psi, theta, phi):
    """Body to world."""
    return R_z(psi) @ R_y(theta) @ R_x(phi)

R_bc = np.diag([1.0, -1.0, -1.0])   # camera -> body (nadir)

R_fwd = np.column_stack([
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
    [1.0, 0.0, 0.0]
])

R_bc_fwd = R_y(CAM_TILT) @ R_fwd

def R_wc(psi, theta, phi, R_bc=R_bc):
    """Camera to world."""
    return R_wb(psi, theta, phi) @ R_bc

# --- Camera intrinsics (L6 notation) ---
W_px, H_px = 640, 480          # image width, height [pixels]
alpha = beta = 459.0           # focal length in pixels (lambda*k, lambda*l)
c_x, c_y = W_px / 2, H_px / 2  # principal point = image center
K = np.array([[alpha, 0.0,  c_x],
              [0.0,  beta,  c_y],
              [0.0,  0.0,   1.0]])
K_inv = np.linalg.inv(K)

def footprint(psi, theta, phi, camera_position):
    """
    Compute the footprint of the camera frame based on camera position and angle
    Returns a 4x2 array: (x,y) ground points of the 4 image corners
    """
    r = np.asarray(camera_position, dtype=float)
    R = R_wc(psi, theta, phi)
    corners = [(0, 0), (W_px, 0), (W_px, H_px), (0, H_px)]   # (xi, eta) pixels

    pts = []
    for xi, eta in corners:
        # 1. pixel -> ray direction (camera frame)
        d_c = K_inv @ np.array([xi, eta, 1.0]) 
        # 2. ray direction in world frame  
        d_w = R @ d_c 
        #    ray points up: never hits ground                           
        if d_w[2] >= 0:                          
            raise ValueError("corner ray misses the ground")
        # how far along the ray until height = 0
        t = -r[2] / d_w[2]       
        # the ground point
        P = r + t * d_w       
        pts.append(P[:2])                        
    return np.array(pts)

def in_image(r, psi, theta, phi,P, R_bc=R_bc_fwd):
    """
    Project world point P  into the camera at pos r with attitute (psi, theta, phi).
    Returns a tuple (visible, u, v) where visible is a boolean indicating if the point is visible,
    and (u, v) are the pixel coordinates in the image.
    """
    r = np.asarray(r, dtype = float)
    P = np.asarray(P, dtype= float)
    p_c = R_wc(psi, theta, phi, R_bc).T @ (P - r)
    if p_c[2] <= 0:
        return False, np.nan, np.nan
    u, v, _ = K @ (p_c / p_c[2])
    visible = bool(0 <= u < W_px and 0 <= v < H_px)
    return visible, u, v

obstacles = [ 
    (10, 20, -5, 5, 15),
    (-25, -15, 10, 25, 8)
]

def los_visible(camera_position, target_position, obstacles, n_steps=200):
    """
    True if the line of sight from the camera to the target is not obstructed by any obstacles.
    """
    for (x0, x1, y0, y1, hb) in obstacles:
        assert x0 < x1 and y0 < y1, f"bad box {(x0, x1, y0, y1, hb)}: min must be < max"
    if len(obstacles) == 0:
        return True
    camera_position = np.asarray(camera_position, dtype=float)
    target_position = np.asarray(target_position, dtype=float)
    # sample the ray and test every sample against every box at once (vectorized: the planner
    # calls this hundreds of times per replan)
    t = np.linspace(0, 1, n_steps)[:, None]
    pts = camera_position + t * (target_position - camera_position)          # (n_steps, 3)
    box = np.asarray(obstacles, dtype=float)                                 # (n_boxes, 5)
    x, y, z = pts[:, 0:1], pts[:, 1:2], pts[:, 2:3]
    inside = ((box[:, 0] <= x) & (x <= box[:, 1]) & (box[:, 2] <= y) & (y <= box[:, 3])
              & (z <= box[:, 4]))
    return not bool(inside.any())

from matplotlib.path import Path

def in_footprint(fp_pts, target_xy):
    """True if ground point target_xy lies inside the footprint polygon."""
    return Path(fp_pts).contains_point(target_xy)

w_target = 0.5    # person width seen from above [m]
n50 = 4   # pixels for 50% detection
s_px = 1.5    # logistic steepness [px]

def p_detect(camera_position, target_xy, beta_fog=0.0, w=w_target):
    """
    Probability the camera detects a (visible) target at ground point target_xy.
    w is the target's critical dimension seen from above [m].
    """
    r = np.asarray(camera_position, dtype=float)
    g = np.array([target_xy[0], target_xy[1], 0.0])
    d = np.linalg.norm(r - g)
    n_px = alpha * w / d
    ratio = (n_px / 2) / n50                
    x0 = 2.7 + 0.7 * ratio
    # Johnson target-transfer curve
    P0 = ratio**x0 / (1 + ratio**x0) 
    # Koschmieder fog attenuation       
    return P0 * np.exp(-beta_fog * d)   

xs_g = np.arange(-40, 40.1, 2.0)      # cell centers, 2 m spacing
ys_g = np.arange(-40, 40.1, 2.0)
p_stay = 0.4
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]   # (di, dj)

def blocked_cells(obstacles):
    """
    Boolean grid, indexed [i, j] = [y, x], True where the cell center lies inside a building.
    Nobody can stand there and the camera can never see the ground there.
    """
    X, Y = np.meshgrid(xs_g, ys_g)          # both shaped (len(ys_g), len(xs_g))
    blocked = np.zeros(X.shape, dtype=bool)
    for (x_min, x_max, y_min, y_max, _) in obstacles:
        blocked |= (x_min <= X) & (X <= x_max) & (y_min <= Y) & (Y <= y_max)
    return blocked

def markov_step(cell, rng, blocked=None):
    """
    Person at grid cell (i, j) = (y index, x index) takes one random step. Returns new (i, j).
    A move off the grid or into a blocked cell is cancelled: the person stays put.
    """
    i, j = cell
    if rng.random() < p_stay:
        return (i, j)
    di, dj = MOVES[rng.integers(4)]
    ni, nj = i + di, j + dj
    if not (0 <= ni < len(ys_g) and 0 <= nj < len(xs_g)):
        return (i, j)
    if blocked is not None and blocked[ni, nj]:
        return (i, j)
    return (ni, nj)

from scipy.ndimage import convolve

q = (1 - p_stay) / 4
CROSS = np.array([[0, 1, 0],
                  [1, 0, 1],
                  [0, 1, 0]])

def predict(belief, blocked=None):
    """
    Predict the next belief using the same transition as markov_step:
    each of the 4 moves has probability q, and a move off the grid or into a
    blocked cell turns into staying put. Blocked cells always end with zero belief.
    """
    open_ = np.ones(belief.shape, dtype=bool) if blocked is None else ~blocked
    b = np.where(open_, belief, 0.0)
    n_open = convolve(open_.astype(float), CROSS, mode='constant', cval=0.0)
    stay = p_stay + q * (4 - n_open)                       # cancelled moves stay
    inflow = q * convolve(b, CROSS, mode='constant', cval=0.0)
    b = np.where(open_, stay * b + inflow, 0.0)
    return b / b.sum()

def sense_map(r, psi, theta, phi, obstacles, beta_fog):
    """
    Compute the probability of detecting a target at each ground cell given the camera pose,
    line-of-sight visibility, and fog attenuation.
    """
    fp = Path(footprint(psi, theta, phi, r))
    V = np.zeros((len(ys_g), len(xs_g)), dtype=bool)    # indexed [i, j] = [y, x]
    Pd = np.zeros((len(ys_g), len(xs_g)))
    for i,y in enumerate(ys_g):
        for j,x in enumerate(xs_g):
            if fp.contains_point((x, y)) and los_visible(r, [x, y, 0], obstacles):
                V[i, j] = True
                Pd[i, j] = p_detect(r, (x, y), beta_fog)
    return V, Pd

def bayes_update(belief, V, Pd, z):
    """Bayes filter update step for the belief state given the observation. z = detected cell (i, j), or None for a missed detection."""
    if z is None:
        b = belief.copy()
        b[V] *= (1 - Pd[V])
    else:
        b = np.zeros_like(belief)
        b[z] = 1.0
    return b / b.sum()

def exact_found_curve(prior, V_list, Pd_list, blocked=None):
    """
    Exact P(person detected at least once by step k), for every k, with no sampling.
    Same step order as the simulation: person moves, then the camera looks.

    q[c] = P(person in cell c AND not yet detected). Each step:
        q <- T q                (Markov move; T conserves mass)
        q <- q * (1 - V * Pd)   (survive this step's look undetected)
    P(found by k) = 1 - sum(q).
    """
    q = np.asarray(prior, dtype=float).copy()
    curve = np.empty(len(V_list))
    for k, (V, Pd) in enumerate(zip(V_list, Pd_list)):
        mass = q.sum()
        if mass > 0:
            q = predict(q, blocked) * mass   # predict renormalizes; restore the undetected mass
        q = q * (1.0 - np.where(V, Pd, 0.0))
        curve[k] = 1.0 - q.sum()
    return curve

def segment(A, B, v_max=2.0, a=1.5, dt=0.5):
    """
    Positions from A to B (3D, same altitude), sampled every dt seconds.
    Starts and ends at rest; constant acceleration a up to v_max (trapezoid speed).
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    L = np.linalg.norm(B - A)                 
    t_a = v_max / a                           
    d_a = 0.5 * a * t_a**2                   
    if 2 * d_a > L:                
        t_a = np.sqrt(L / a)
        d_a = L / 2
    v_pk = a * t_a                    
    T = 2 * t_a + (L - 2 * d_a) / v_pk        

    pts = []
    for t in np.arange(0, T + 1e-9, dt):
        if t < t_a:                      
            s = 0.5 * a * t**2
        elif t < T - t_a:                
            s = d_a + v_pk * (t - t_a)
        else:                              
            s = L - 0.5 * a * (T - t)**2
        pts.append(A + (s / L) * (B - A))   
    return pts