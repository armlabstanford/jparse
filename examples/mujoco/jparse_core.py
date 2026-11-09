"""
J-PARSE: Jacobian-based Projection Algorithm for Resolving Singularities Effectively

This module provides the core JParse class for singularity-robust inverse kinematics.

Same algorithm as jparse_robotics.JParseCore (src/jparse_robotics/core.py; identical output on
random and near-singular Jacobians). Bundled here because the Docker image runs Python 3.8 and the
package needs 3.9+.
"""

from typing import Optional, Tuple, Union
import numpy as np
from numpy.typing import ArrayLike, NDArray


class JParse:
    """
    J-PARSE: Jacobian-based Projection Algorithm for Resolving Singularities Effectively.

    This class provides a singularity-robust inverse kinematics solution by:
    1. Decomposing the Jacobian using SVD
    2. Projecting out singular directions
    3. Smoothly scaling motion in near-singular directions

    Example:
        >>> import numpy as np
        >>> from jparse import JParse
        >>>
        >>> jparse = JParse()
        >>> J = np.array([[1.0, 0.5], [0.0, 1.0]])  # Example Jacobian
        >>> J_inv = jparse.compute(J)
        >>>
        >>> # Use for velocity control
        >>> v_desired = np.array([0.1, 0.2])
        >>> dq = J_inv @ v_desired
    """

    def __init__(self, gamma: float = 0.1) -> None:
        """
        Initialize the JParse solver.

        Args:
            gamma: Default threshold for singularity detection (0 < gamma < 1).
                   Singular values below gamma * sigma_max are considered singular.
                   Default is 0.1.
        """
        if not 0 < gamma < 1:
            raise ValueError("gamma must be between 0 and 1 (exclusive)")
        self._default_gamma = gamma

    @property
    def default_gamma(self) -> float:
        """Get the default gamma threshold."""
        return self._default_gamma

    @default_gamma.setter
    def default_gamma(self, value: float) -> None:
        """Set the default gamma threshold."""
        if not 0 < value < 1:
            raise ValueError("gamma must be between 0 and 1 (exclusive)")
        self._default_gamma = value

    @staticmethod
    def _svd_compose(
        U: NDArray[np.floating],
        S: Union[list, NDArray[np.floating]],
        Vt: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """
        Recompose a matrix from its SVD components: U @ diag(S) @ Vt

        Args:
            U: Left singular vectors (m x k)
            S: Singular values (1D array of length k)
            Vt: Right singular vectors transposed (k x n)

        Returns:
            Reconstructed matrix (m x n)
        """
        S_arr = np.asarray(S)
        k = len(S_arr)
        S_diag = np.zeros((U.shape[1], Vt.shape[0]))
        np.fill_diagonal(S_diag[:k, :k], S_arr)
        return U @ S_diag @ Vt

    def compute(
        self,
        J: ArrayLike,
        gamma: Optional[float] = None,
        return_nullspace: bool = False,
        singular_direction_gain_position: float = 1.0,
        singular_direction_gain_orientation: float = 1.0,
        position_dimensions: Optional[int] = None,
        angular_dimensions: Optional[int] = None
    ) -> Union[NDArray[np.floating], Tuple[NDArray[np.floating], NDArray[np.floating]]]:
        """
        Compute the J-PARSE inverse of a Jacobian matrix.

        This is the main method for computing the singularity-robust pseudo-inverse
        of a Jacobian matrix using the J-PARSE algorithm.

        Args:
            J: Jacobian matrix (m x n) as a numpy array or array-like.
            gamma: Threshold for singularity detection (default: instance default).
                   Values below gamma * sigma_max are considered singular.
            return_nullspace: If True, also return the nullspace projection matrix.
            singular_direction_gain_position: Gain for singular directions in position
                                               space (default: 1.0).
            singular_direction_gain_orientation: Gain for singular directions in
                                                  orientation space (default: 1.0).
            position_dimensions: Number of position dimensions (for separate gains).
                                 If None, all dimensions use position gain.
            angular_dimensions: Number of angular dimensions (for separate gains).

        Returns:
            If return_nullspace is False:
                J_parse: The J-PARSE inverse (n x m) numpy array
            If return_nullspace is True:
                Tuple of (J_parse, J_nullspace) where J_nullspace is the
                nullspace projection matrix (n x n)

        Raises:
            ValueError: If J is not a valid 2D array or gamma is out of range.

        Example:
            >>> jparse = JParse(gamma=0.1)
            >>> J = np.array([[1.0, 0.0], [0.0, 0.01]])  # Near-singular
            >>> J_inv = jparse.compute(J)
            >>> # Motion in singular direction is smoothly damped
        """
        # Convert to numpy array and validate
        J = np.asarray(J, dtype=np.float64)
        if J.ndim != 2:
            raise ValueError(f"Jacobian must be a 2D array, got {J.ndim}D")

        if gamma is None:
            gamma = self._default_gamma
        elif not 0 < gamma < 1:
            raise ValueError("gamma must be between 0 and 1 (exclusive)")

        # Perform SVD decomposition
        U, S, Vt = np.linalg.svd(J, full_matrices=True)
        sigma_max = np.max(S) if len(S) > 0 else 1.0

        # Handle edge case of zero Jacobian
        if sigma_max == 0:
            J_parse = np.zeros((J.shape[1], J.shape[0]))
            if return_nullspace:
                return J_parse, np.eye(J.shape[1])
            return J_parse

        # Compute adjusted condition numbers
        adjusted_condition_numbers = S / sigma_max

        # Build projection Jacobian (exclude singular directions)
        U_proj_cols = []
        S_proj = []
        for i, s in enumerate(S):
            if s > gamma * sigma_max:
                U_proj_cols.append(U[:, i:i+1])
                S_proj.append(s)

        if len(U_proj_cols) > 0:
            U_proj = np.hstack(U_proj_cols)
            J_proj = self._svd_compose(U_proj, S_proj, Vt)
        else:
            # All directions are singular - use full J with clamped values
            J_proj = self._svd_compose(U, [gamma * sigma_max] * len(S), Vt)

        # Build safety Jacobian (clamp small singular values)
        S_safety = np.array([
            s if (s / sigma_max) > gamma else gamma * sigma_max
            for s in S
        ])
        J_safety = self._svd_compose(U, S_safety, Vt)

        # Find singular direction projection components
        U_sing_cols = []
        phi_values = []
        has_singular_directions = False

        for i, acn in enumerate(adjusted_condition_numbers):
            if acn <= gamma:
                has_singular_directions = True
                U_sing_cols.append(U[:, i:i+1])
                phi_values.append(acn / gamma)

        # Initialize singular projection matrix
        Phi_singular = np.zeros((U.shape[0], U.shape[0]))

        if has_singular_directions:
            U_sing = np.hstack(U_sing_cols)
            Phi_mat = np.diag(phi_values)

            # Determine gains based on provided dimensions
            if position_dimensions is None and angular_dimensions is None:
                gain_dimension = J.shape[0]
                gains = np.full(gain_dimension, singular_direction_gain_position)
            elif angular_dimensions is None and position_dimensions is not None:
                gains = np.full(position_dimensions, singular_direction_gain_position)
            elif position_dimensions is None and angular_dimensions is not None:
                gains = np.full(angular_dimensions, singular_direction_gain_orientation)
            else:
                gains = np.concatenate([
                    np.full(position_dimensions, singular_direction_gain_position),
                    np.full(angular_dimensions, singular_direction_gain_orientation)
                ])

            Kp_singular = np.diag(gains)
            Phi_singular = U_sing @ Phi_mat @ U_sing.T @ Kp_singular

        # Compute pseudo-inverses
        J_safety_pinv = np.linalg.pinv(J_safety)
        J_proj_pinv = np.linalg.pinv(J_proj)

        # Compute J-PARSE
        if has_singular_directions:
            J_parse = J_safety_pinv @ J_proj @ J_proj_pinv + J_safety_pinv @ Phi_singular
        else:
            J_parse = J_safety_pinv @ J_proj @ J_proj_pinv

        if return_nullspace:
            J_nullspace = np.eye(J_safety.shape[1]) - J_safety_pinv @ J_safety
            return np.asarray(J_parse), np.asarray(J_nullspace)

        return np.asarray(J_parse)

    def __call__(
        self,
        J: ArrayLike,
        **kwargs
    ) -> Union[NDArray[np.floating], Tuple[NDArray[np.floating], NDArray[np.floating]]]:
        """
        Callable interface to compute().

        Allows using the JParse instance as a function.

        Example:
            >>> jparse = JParse()
            >>> J_inv = jparse(J)  # Same as jparse.compute(J)
        """
        return self.compute(J, **kwargs)

    @staticmethod
    def condition_number(J: ArrayLike) -> float:
        """
        Compute the condition number of a Jacobian matrix.

        Args:
            J: Jacobian matrix

        Returns:
            Condition number (sigma_max / sigma_min). Returns inf if singular.
        """
        J = np.asarray(J)
        S = np.linalg.svd(J, compute_uv=False)
        if len(S) == 0 or S[-1] == 0:
            return np.inf
        return S[0] / S[-1]

    @staticmethod
    def manipulability(J: ArrayLike) -> float:
        """
        Compute the manipulability measure of a Jacobian matrix.

        The manipulability measure is sqrt(det(J @ J.T)), which represents
        the volume of the manipulability ellipsoid.

        Args:
            J: Jacobian matrix

        Returns:
            Manipulability measure (>= 0). Zero indicates singularity.
        """
        J = np.asarray(J)
        return float(np.sqrt(np.linalg.det(J @ J.T)))

    @staticmethod
    def inverse_condition_number(J: ArrayLike) -> float:
        """
        Compute the inverse condition number (sigma_min / sigma_max).

        This is a measure of how far from singularity the configuration is.
        Values close to 1 indicate good conditioning, values close to 0
        indicate near-singularity.

        Args:
            J: Jacobian matrix

        Returns:
            Inverse condition number (0 <= value <= 1).
        """
        J = np.asarray(J)
        S = np.linalg.svd(J, compute_uv=False)
        if len(S) == 0 or S[0] == 0:
            return 0.0
        return S[-1] / S[0]
