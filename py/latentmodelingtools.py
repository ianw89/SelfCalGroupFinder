import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

def weighted_whiten(X, weights, eps=1e-12):
    """
    X: (N, p)
    weights: length N

    Rescale and PCA-whiten data with weights.

    Returns:
    Xwhite: (N, p) whitened data
    mu: (p,) weighted means
    W: (p, p) whitening matrix
    """

    weights = np.asarray(weights)
    weights = weights / weights.sum()
    print(np.percentile(weights, [0, 1, 10, 50, 90, 99, 100]))

    # weighted mean
    mu = np.sum(weights[:, None] * X, axis=0)

    Xc = X - mu

    # Weighted std dev
    sigma = np.sqrt(np.sum(weights[:, None] * Xc**2, axis=0))

    Xs = Xc / sigma

    # weighted covariance
    C = (Xs * weights[:, None]).T @ Xs

    eigvals, eigvecs = np.linalg.eigh(C)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    
    # whitening matrix
    W = np.diag(1/sigma) @ eigvecs @ np.diag(1/np.sqrt(eigvals + eps))

    Xwhite = Xc @ W

    return Xwhite, mu, sigma, W


def plot_explained_variance(explained_variance_ratio, title='Explained Variance Ratio'):
    n_features = len(explained_variance_ratio)

    # Explained variance
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(range(1, n_features+1), explained_variance_ratio, color='steelblue')
    axes[0].set_xlabel('PCA Component')
    axes[0].set_ylabel('Explained Variance Ratio')
    axes[0].set_title(title)

    axes[1].plot(range(1, n_features+1), np.cumsum(explained_variance_ratio), 'ko-')
    axes[1].axhline(0.95, color='red', linestyle='--', label='95%')
    axes[1].axhline(0.99, color='orange', linestyle='--', label='99%')
    axes[1].set_xlabel('Number of PCA Components')
    axes[1].set_ylabel('Cumulative Explained Variance')
    axes[1].set_title(title + ' (Cumulative)')
    axes[1].legend()
    plt.tight_layout()
    plt.show()


def congruence_coefficients(loadings_a, loadings_b):
    """
    Compute Tucker's congruence coefficient (cosine similarity of loading vectors)
    between every pair of components in two loading matrices.

    loadings_a: (k_a, p) array - rows are components, columns are features
    loadings_b: (k_b, p) array - rows are components, columns are features

    Returns:
    C: (k_a, k_b) array where C[i, j] is the congruence coefficient between
       component i of loadings_a and component j of loadings_b. Values range
       from -1 to 1; |C| close to 1 means the two components point in (nearly)
       the same direction in feature space.
    """
    loadings_a = np.asarray(loadings_a, dtype=float)
    loadings_b = np.asarray(loadings_b, dtype=float)

    norm_a = np.linalg.norm(loadings_a, axis=1, keepdims=True)
    norm_b = np.linalg.norm(loadings_b, axis=1, keepdims=True)
    norm_a[norm_a == 0] = 1.0
    norm_b[norm_b == 0] = 1.0

    a_unit = loadings_a / norm_a
    b_unit = loadings_b / norm_b

    return a_unit @ b_unit.T


def match_components(loadings_ref, loadings_other):
    """
    Find the best permutation and sign flip of loadings_other's components
    so they align with loadings_ref's components, using the Hungarian algorithm
    on 1 - |congruence| as the cost (so highly correlated components, regardless
    of sign, are matched up).

    loadings_ref: (k, p) array
    loadings_other: (k, p) array (must have the same number of components as loadings_ref)

    Returns:
    perm: (k,) array of indices into loadings_other, such that loadings_other[perm[i]]
          is matched to loadings_ref[i]
    signs: (k,) array of +1/-1, the sign to apply to loadings_other[perm[i]] to align
           it with loadings_ref[i]
    congruence: (k,) array, the (signed, i.e. post sign-flip) congruence coefficient
                for each matched pair
    """
    loadings_ref = np.asarray(loadings_ref, dtype=float)
    loadings_other = np.asarray(loadings_other, dtype=float)
    if loadings_ref.shape[0] != loadings_other.shape[0]:
        raise ValueError("loadings_ref and loadings_other must have the same number of components")

    C = congruence_coefficients(loadings_ref, loadings_other)
    cost = 1.0 - np.abs(C)
    row_ind, col_ind = linear_sum_assignment(cost)

    # row_ind should already be 0..k-1 in order from linear_sum_assignment, but sort just in case
    order = np.argsort(row_ind)
    perm = col_ind[order]
    matched_c = C[row_ind[order], perm]
    signs = np.sign(matched_c)
    signs[signs == 0] = 1.0

    congruence = matched_c * signs  # i.e. abs(matched_c), but keeps the sign-corrected value explicit

    return perm, signs, congruence


def align_loadings(loadings_ref, loadings_other):
    """
    Convenience wrapper around match_components: reorders and sign-flips
    loadings_other so its components line up with loadings_ref's components,
    ready for direct side-by-side comparison (e.g. in a dataframe or plot).

    loadings_ref: (k, p) array
    loadings_other: (k, p) array

    Returns:
    aligned: (k, p) array, the reordered/sign-flipped version of loadings_other
    perm: (k,) array, the permutation applied (indices into the original loadings_other)
    signs: (k,) array, the signs applied
    congruence: (k,) array, congruence coefficient of each aligned pair vs loadings_ref
    """
    perm, signs, congruence = match_components(loadings_ref, loadings_other)
    aligned = loadings_other[perm] * signs[:, None]
    return aligned, perm, signs, congruence


def principal_angles(basis_a, basis_b, k=None):
    """
    Compute the principal angles (in degrees) between the subspaces spanned by
    the rows of basis_a and basis_b (e.g. the top-k rows of a PCA components_ matrix).

    basis_a: (k_a, p) array - each row is a basis vector (need not be orthonormal;
             will be orthonormalized internally via QR)
    basis_b: (k_b, p) array - each row is a basis vector
    k: optional int, number of leading rows (components) to use from each basis.
       If None, all rows of basis_a/basis_b are used (they must then have the
       same number of rows).

    Returns:
    angles_deg: array of principal angles in degrees, length min(k_a, k_b) (or k).
                0 degrees means the subspaces are identical; 90 degrees means
                they are orthogonal.
    """
    basis_a = np.asarray(basis_a, dtype=float)
    basis_b = np.asarray(basis_b, dtype=float)

    if k is not None:
        basis_a = basis_a[:k]
        basis_b = basis_b[:k]

    # Orthonormalize each basis (rows -> columns for QR, then back)
    Qa, _ = np.linalg.qr(basis_a.T)
    Qb, _ = np.linalg.qr(basis_b.T)

    # Singular values of Qa^T Qb are the cosines of the principal angles
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)

    angles_deg = np.degrees(np.arccos(s))
    return np.sort(angles_deg)