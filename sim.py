"""One gesture-recognition episode: drone + wind + camera + walking person + CNN sensor + belief.

Policies (where the drone tries to be, relative to the person):
    "fixed"   B1: in front of the person at a fixed standoff, no planning
    "active"  expected-information-gain planner, with wind compensation
    "active_nocomp"  B2: same planner, but the controller ignores the wind estimate

Scenario "walls": 2 m walls (parked vans, hedges, kiosks) at random around the person block the
line of sight (midterm los_visible). The drone always flies above wall top + clearance, so walls
never collide with it; it can regain the view by flying around a wall or climbing over it.
"""
import numpy as np

from drone_sensor import R_bc_fwd, in_image, los_visible
from dynamics import DT, WindKF, blur_px, drone_step, hover_command
from target import (BETA_MAX, PERSON_SIGMA_V, PersonKF, SensorModel, belief_update, effective_range, entropy,
                    hand_position, person_step, viewing_angle)

READ_EVERY = 5          # CNN reading every 5 steps = 2 Hz (consecutive frames are near-duplicates)
COMMIT = 0.99           # commit the drone command once max_g b(g) >= COMMIT
T_MAX = 60.0            # give up after this long [s]
ALT = 2.5               # nominal altitude [m]
R_FIX = 5.0             # B1 standoff [m]
R_MIN, R_MAX = 1.5, 10.0
ALT_MIN, ALT_MAX = 1.5, 4.0
STEP_R, STEP_PHI, STEP_ALT = 1.0, np.radians(20), 0.5
MOVE_COST = 0.01        # bits per metre of setpoint change
N_VIS_SAMPLES = 8       # person-position samples for P(hand in view)
VIS_HORIZON = 1.0       # judge visibility over where the person may be this far ahead [s]

WALL_HEIGHT = 2.0       # obstacle height [m]: vans, hedges, kiosks
N_WALLS = 6
WALL_RING = (2.0, 7.0)  # wall centres lie this far from the person's start [m]
WALL_LEN = (1.5, 4.0)   # long side [m]
WALL_THICK = 0.5        # short side [m]
CLEARANCE = 0.5         # drone stays this far above the wall tops [m]
PERSON_CLEAR = 1.0      # no wall within this distance of the person's start [m]
PERSON_MARGIN = 0.3     # the person does not walk into a wall (body radius) [m]


def random_walls(rng, n=N_WALLS):
    """n axis-aligned walls (x_min, x_max, y_min, y_max, z_max) around the origin, each randomly
    oriented along x or y, none within PERSON_CLEAR of the origin (the person's start)."""
    walls = []
    while len(walls) < n:
        rho, ang = rng.uniform(*WALL_RING), rng.uniform(-np.pi, np.pi)
        cx, cy = rho * np.cos(ang), rho * np.sin(ang)
        length = rng.uniform(*WALL_LEN)
        hx, hy = (length / 2, WALL_THICK / 2) if rng.random() < 0.5 else (WALL_THICK / 2, length / 2)
        box = (cx - hx, cx + hx, cy - hy, cy + hy, WALL_HEIGHT)
        if not inside_any(np.zeros(2), [box], PERSON_CLEAR):
            walls.append(box)
    return walls


def inside_any(p, walls, margin=0.0):
    """True if ground point p is inside any wall's footprint grown by margin."""
    return any(x0 - margin <= p[0] <= x1 + margin and y0 - margin <= p[1] <= y1 + margin
               for x0, x1, y0, y1, _ in walls)


def min_altitude(walls):
    return max(ALT_MIN, WALL_HEIGHT + CLEARANCE) if walls else ALT_MIN


def yaw_to(x, p):
    """Yaw that points the drone's nose (and camera) at ground point p."""
    return float(np.arctan2(p[1] - x[1], p[0] - x[0]))


def hand_visible(x, hand, heading, walls=()):
    """Camera sees the palm: hand projects inside the image, the palm is not edge-on/behind,
    and no wall blocks the line of sight."""
    seen, _, _ = in_image(x, yaw_to(x, hand), 0.0, 0.0, hand, R_bc=R_bc_fwd)
    return (seen and viewing_angle(hand, heading, x) < BETA_MAX
            and (len(walls) == 0 or los_visible(x, hand, walls)))


def mutual_information(b, lik):
    """Expected entropy reduction of the gesture belief from one reading: H(b) - E_z H(b')."""
    pz = b @ lik
    joint = b[:, None] * lik
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(joint > 0, joint * np.log2(lik / pz[None, :]), 0.0)
    return float(terms.sum())


def setpoint(p, r, phi, alt):
    return np.array([p[0] + r * np.cos(phi), p[1] + r * np.sin(phi), alt])


def candidate_viewpoints(r, phi, alt, heading, alt_min=ALT_MIN):
    """Local moves {hover, closer, back, left, right, up, down} around the current viewpoint, plus a
    coarse grid of viewpoints on the palm side of the person (so the planner is never stuck
    behind the person, where no single local move reveals the palm)."""
    local = [(r, phi, alt), (r - STEP_R, phi, alt), (r + STEP_R, phi, alt),
             (r, phi + STEP_PHI, alt), (r, phi - STEP_PHI, alt),
             (r, phi, alt + STEP_ALT), (r, phi, alt - STEP_ALT)]
    grid = [(rc, heading + np.radians(dphi), ac)
            for rc in (2.0, 3.0, 4.0, 6.0) for dphi in (-40, -20, 0, 20, 40) for ac in (2.0, 2.5, 3.0, 4.0)]
    cands = {(float(np.clip(rc, R_MIN, R_MAX)), float(pc), float(np.clip(ac, alt_min, ALT_MAX)))
             for rc, pc, ac in local + grid}                            # set: clipping makes duplicates
    return sorted(cands)


def plan_active(b, p_hat, P_pos, heading, r, phi, alt, blur, sensor, rng, walls=()):
    """Next-best view: the viewpoint (r, phi, alt) around the estimated person that maximizes
    P(palm in view) * expected information gain - MOVE_COST * distance to get there."""
    spread = P_pos + (PERSON_SIGMA_V * VIS_HORIZON) ** 2 * np.eye(2)   # where the person may walk to
    people = rng.multivariate_normal(p_hat, spread, N_VIS_SAMPLES)
    hand = hand_position(p_hat)
    here = setpoint(p_hat, r, phi, alt)
    best, best_score = (r, phi, alt), -np.inf
    for rc, pc, ac in candidate_viewpoints(r, phi, alt, heading, min_altitude(walls)):
        xc = setpoint(p_hat, rc, pc, ac)
        p_vis = np.mean([hand_visible(xc, hand_position(q), heading, walls) for q in people])
        if p_vis == 0:
            continue
        d_eff = effective_range(np.linalg.norm(xc - hand), viewing_angle(hand, heading, xc))
        gain = mutual_information(b, sensor.likelihood(d_eff, blur))
        score = p_vis * gain - MOVE_COST * np.linalg.norm(xc - here)
        if score > best_score:
            best, best_score = (rc, pc, ac), score
    return best


def run_episode(policy, wind, seed, sensor=None, record=False, r_fix=R_FIX, walls=False):
    """walls=True adds random walls; they come from their own generator, seeded by `seed`, so every
    method sees the same walls and the open-field episodes are unchanged."""
    sensor = sensor or SensorModel()
    rng = np.random.default_rng(seed)
    walls = random_walls(np.random.default_rng([seed, 1])) if walls else []
    n_cls = len(sensor.classes)
    g = int(rng.integers(n_cls))                                   # hidden gesture

    p, v, heading = np.zeros(2), np.zeros(2), rng.uniform(-np.pi, np.pi)
    phi0 = rng.uniform(-np.pi, np.pi)                              # drone starts 8 m away, any side
    x = setpoint(p, 8.0, phi0, ALT)
    w = wind.initial(rng)
    drone_kf, person_kf = WindKF(x, q_wind=max(wind.q, 1e-4)), PersonKF(p)
    b = np.full(n_cls, 1.0 / n_cls)
    r, phi, alt = 8.0, phi0, max(ALT, min_altitude(walls))
    heading_seen = heading                                          # last heading the camera saw
    compensate = policy != "active_nocomp"
    log = {k: [] for k in ("t", "x", "p", "b", "visible", "d", "blur", "x_des", "heading")}
    visible_steps, track_err = 0, []

    for k in range(int(T_MAX / DT)):
        t = k * DT
        blur = blur_px(w, wind)
        if k % READ_EVERY == 0:                                    # replan at the reading rate
            if policy == "fixed":
                r, phi, alt = r_fix, heading_seen, max(ALT, min_altitude(walls))
            else:
                r, phi, alt = plan_active(b, person_kf.p_hat, person_kf.P[:2, :2], heading_seen,
                                          r, phi, alt, blur, sensor, rng, walls)
        x_des = setpoint(person_kf.p_hat, r, phi, alt)
        u = hover_command(drone_kf.x_hat, drone_kf.w_hat, x_des, compensate)
        x = drone_step(x, u, w)
        w = wind.step(w, rng)
        p_new, v, heading = person_step(p, v, heading, rng)
        if inside_any(p_new, walls, PERSON_MARGIN):                  # bumped into a wall: turn back
            v = -v
        else:
            p = p_new
        drone_kf.predict(u)
        drone_kf.update(x + 0.1 * rng.standard_normal(3))
        person_kf.predict()

        hand = hand_position(p)
        visible = hand_visible(x, hand, heading, walls)
        visible_steps += visible
        track_err.append(np.linalg.norm(x - x_des))
        d = float(np.linalg.norm(x - hand))
        if visible:
            person_kf.update(p + 0.2 * rng.standard_normal(2))      # person localized in the image
            heading_seen = heading
            if k % READ_EVERY == 0:
                d_eff = effective_range(d, viewing_angle(hand, heading, x))
                z = sensor.measure(g, d_eff, blur, rng)
                b = belief_update(b, z, sensor.likelihood(d_eff, blur))
        if record:
            for key, val in (("t", t), ("x", x), ("p", p), ("b", b), ("visible", visible),
                             ("d", d), ("blur", blur), ("x_des", x_des), ("heading", heading)):
                log[key].append(np.copy(val))
        if b.max() >= COMMIT:
            break

    result = {"gesture": g, "decision": int(b.argmax()), "committed": bool(b.max() >= COMMIT),
              "t_decide": (k + 1) * DT, "correct": bool(b.max() >= COMMIT and b.argmax() == g),
              "frac_visible": visible_steps / (k + 1), "track_err": float(np.mean(track_err)),
              "final_entropy": entropy(b)}
    if record:
        result["log"] = {key: np.array(val) for key, val in log.items()}
        result["log"]["walls"] = np.array(walls).reshape(-1, 5)
    return result
