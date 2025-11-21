import numpy as np

def polynomial_basis_matrix(t, degree=5, max_derivative=2):
    """
    Generate the polynomial basis matrix M(t) for evaluating a polynomial
    and its derivatives.

    Parameters:
        t (float): Time at which to evaluate the polynomial
        degree (int): Degree of the polynomial (default: 5)
        max_derivative (int): Maximum derivative order (default: 2)

    Returns:
        M (np.ndarray): Basis matrix of shape (max_derivative+1, degree+1)
    """
    M = np.zeros((max_derivative + 1, degree + 1))

    for i in range(max_derivative + 1):  # Derivative order
        for j in range(degree + 1):      # Polynomial term
            if j >= i:
                factorial_ratio = np.math.factorial(j) / np.math.factorial(j - i)
                M[i, j] = factorial_ratio * (t ** (j - i))

    return M

def _build_constraint_matrix(t0, tf, degree=5):
    """
    Build the constraint matrix A for polynomial trajectory optimization.

    Helper function to eliminate duplicate matrix construction code.

    Returns:
        A (np.ndarray): Constraint matrix of shape (6, 6)
    """
    M_t0 = polynomial_basis_matrix(t0, degree)
    M_tf = polynomial_basis_matrix(tf, degree)
    return np.vstack([M_t0, M_tf])

def solve_polynomial_coefficients(t0, tf, p0, v0, a0, pf, vf, af):
    """
    Solve for polynomial coefficients given boundary conditions (1D).

    Parameters:
        t0, tf: Initial and final times
        p0, v0, a0: Initial position, velocity, acceleration (scalars)
        pf, vf, af: Final position, velocity, acceleration (scalars)

    Returns:
        coeffs (np.ndarray): Polynomial coefficients [a0, a1, ..., a5]
    """
    A = _build_constraint_matrix(t0, tf)
    b = np.array([p0, v0, a0, pf, vf, af])
    return np.linalg.solve(A, b)

def evaluate_polynomial(coeffs, t):
    """
    Evaluate a polynomial and its first two derivatives at time t.

    Parameters:
        coeffs (np.ndarray): Polynomial coefficients [a0, a1, ..., a5]
        t (float): Time at which to evaluate

    Returns:
        pos, vel, acc (float): Position, velocity, and acceleration at time t
    """
    M = polynomial_basis_matrix(t, degree=len(coeffs) - 1)
    result = M @ coeffs
    return result[0], result[1], result[2]

def solve_polynomial_trajectory_3d(t0, tf, p0, v0, a0, pf, vf, af):
    """
    Solve for polynomial coefficients for all 3 axes (x, y, z) simultaneously.

    Vectorized version that solves for x, y, z trajectories at once.

    Parameters:
        t0, tf: Initial and final times (scalars)
        p0, v0, a0: Initial position, velocity, acceleration (shape (3,))
        pf, vf, af: Final position, velocity, acceleration (shape (3,))

    Returns:
        coeffs (np.ndarray): Polynomial coefficients of shape (3, 6)
                            coeffs[i, :] = [a0, a1, ..., a5] for axis i

    Example:
        >>> coeffs = solve_polynomial_trajectory_3d(0, 5,
        ...     np.array([0, 0, 0.5]), np.zeros(3), np.zeros(3),
        ...     np.array([1, 0, 1]), np.zeros(3), np.zeros(3))
        >>> coeffs.shape
        (3, 6)
    """
    A = _build_constraint_matrix(t0, tf)

    b = np.column_stack([
        [p0[0], v0[0], a0[0], pf[0], vf[0], af[0]],
        [p0[1], v0[1], a0[1], pf[1], vf[1], af[1]],
        [p0[2], v0[2], a0[2], pf[2], vf[2], af[2]] 
    ])
    coeffs = np.linalg.solve(A, b) 

    return coeffs.T 

def evaluate_polynomial_3d(coeffs_3d, t):
    """
    Evaluate 3D polynomial trajectory and its derivatives at time t.

    Parameters:
        coeffs_3d (np.ndarray): Polynomial coefficients of shape (3, 6)
                                Each row is [a0, a1, a2, a3, a4, a5] for x, y, z
        t (float): Time at which to evaluate

    Returns:
        pos, vel, acc (np.ndarray): Position, velocity, acceleration [x, y, z]
    """
    M = polynomial_basis_matrix(t, degree=coeffs_3d.shape[1] - 1)

    result = M @ coeffs_3d.T

    return result[0, :], result[1, :], result[2, :]