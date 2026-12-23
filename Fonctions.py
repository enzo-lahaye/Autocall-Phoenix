"""Fonctions du projet autocallable Phoenix (V2).

Organisation : une section par partie du rapport.
    Partie 0   : paiement d'un Phoenix sur une trajectoire (version pédagogique, scalaire).
    Partie 1   : brownien, GBM, Black-Scholes, Monte Carlo, recherche de zéro et volatilité implicite,
                 pricer Phoenix vectorisé et coupon d'équilibre.
    Partie 2   : Heston (fonction caractéristique, simulation Euler / QE / QE-M, calibration par LSQ ou
                 CMA-ES, Phoenix sous Heston) et outils de visualisation des paramètres.
    Partie 3   : couverture delta discrète (vanille et Phoenix), coûts de transaction,
                 prix et delta du Phoenix sur une grille (Black-Scholes), couverture dans un monde Heston.
    Partie 4   : Deep Hedging (PyTorch) : P&L d'une stratégie quelconque, réseau de couverture, critères CVaR
                 (Rockafellar-Uryasev) et quadratique, entraînement, évaluation.
    Partie 5   : structuration pour deux clients : espace des structures, étage 1 (prix, risque du client, CVaR
                 sans couverture), algorithme génétique, recherche aléatoire,
                 étage 2 (couverture d'une structure quelconque par deep hedging).

Conventions : S0 = 100, r = 3 %, q = 2 %. Les prix du Phoenix sont en fraction du nominal.
Paramètres de Heston : p = (v0, kappa, theta, xi, rho). Graine par défaut : 42.
"""
import copy
import itertools
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

# ============================================================================
#  Paramètres de référence (communs à tout le projet)
# ============================================================================
S0_REF, R_REF, Q_REF, SIGMA_REF = 100.0, 0.03, 0.02, 0.20
DATES_OBS = np.arange(1, 9) * 0.25                 # 8 dates trimestrielles, maturité 2 ans
BARRIERES = (1.00, 0.70, 0.60)                     # (rappel B_a, coupon B_c, protection B_p)
HESTON_REF = (0.04, 1.5, 0.04, 0.5, -0.7)          # (v0, kappa, theta, xi, rho)
PARAM_NAMES = ("v0", "kappa", "theta", "xi", "rho")


# ############################################################################
#  PARTIE 0 — L'autocallable Phoenix
# ############################################################################

def phoenix_une_trajectoire(perf, obs_times, r, ac, cpn, prot, detail=False):
    """Paiement d'un Phoenix à effet mémoire sur UNE trajectoire (algorithme 1 du rapport).

    perf : performances P_i = S_{t_i}/S_0 (peut être plus courte que obs_times si le produit est rappelé).
    Retourne (A, B) : A = valeur actuelle du capital, B = valeur actuelle du NOMBRE de coupons.
    La valeur de la trajectoire pour un coupon c par période est A + c * B.
    Si detail=True, retourne aussi la liste des flux date par date (pour les tableaux).
    """
    A, B, m = 0.0, 0.0, 0                          # m : coupons manqués en mémoire
    flux = []
    n = len(obs_times)
    for i, t in enumerate(obs_times):
        df = np.exp(-r * t)
        p = perf[i]
        nb_cpn, capital = 0, 0.0
        if p >= cpn:                               # coupon courant + coupons en mémoire
            nb_cpn = 1 + m
            B += nb_cpn * df
            m = 0
        else:                                      # coupon manqué, mis en mémoire
            m += 1
        if p >= ac:                                # rappel : nominal remboursé, le produit s'arrête
            capital = 1.0
        elif i == n - 1:                           # maturité : protégé ou perte en capital
            capital = 1.0 if p >= prot else p
        A += capital * df
        flux.append(dict(i=i + 1, t=t, P=p, coupons=nb_cpn, memoire=m, capital=capital, df=df))
        if p >= ac:
            break
    return (A, B, flux) if detail else (A, B)


# ############################################################################
#  PARTIE 1 — Black-Scholes et Monte Carlo
# ############################################################################

# ----------------------------------------------------------------------------
#  1.1  Mouvement brownien, GBM, formule de Black-Scholes
# ----------------------------------------------------------------------------

def simulate_bm(T, n, n_paths, seed=42):
    """Mouvement brownien sur [0, T] en n pas : dW = sqrt(dt) Z, puis somme cumulée.
    Retourne (t, W), W de forme (n_paths, n + 1) avec W[:, 0] = 0."""
    rng = np.random.default_rng(seed)
    dW = np.sqrt(T / n) * rng.standard_normal((n_paths, n))
    W = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dW, axis=1)], axis=1)
    return np.linspace(0.0, T, n + 1), W


def simulate_gbm(S0, drift, sigma, T, n, n_paths, seed=42):
    """GBM sur une grille régulière par la solution exacte S_t = S0 exp((drift - sigma^2/2) t + sigma W_t).
    drift = mu sous P, r - q sous Q. Retourne (t, S), S de forme (n_paths, n + 1)."""
    t, W = simulate_bm(T, n, n_paths, seed)
    return t, S0 * np.exp((drift - 0.5 * sigma**2) * t + sigma * W)


def simulate_gbm_paths(S0, r, q, sigma, obs_times, n_paths, seed=42):
    """Sous-jacent sous Q aux seules dates d'observation (simulation exacte, aucun biais de discrétisation).
    Retourne une matrice (n_paths, n_obs)."""
    rng = np.random.default_rng(seed)
    obs_times = np.asarray(obs_times, dtype=float)
    dt = np.diff(np.concatenate(([0.0], obs_times)))
    Z = rng.standard_normal((n_paths, len(obs_times)))
    log_increments = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    return S0 * np.exp(np.cumsum(log_increments, axis=1))


def _d1_d2(S0, K, T, r, q, sigma):
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def bs_price(S0, K, T, r, q, sigma, option="call"):
    """Prix Black-Scholes d'un call ou d'un put européen (taux de dividende continu q)."""
    d1, d2 = _d1_d2(S0, K, T, r, q, sigma)
    if option == "call":
        return S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)


def bs_vega(S0, K, T, r, q, sigma):
    """Vega = dC/dsigma = S0 e^{-qT} phi(d1) sqrt(T) (identique pour call et put)."""
    d1, _ = _d1_d2(S0, K, T, r, q, sigma)
    return S0 * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


# ----------------------------------------------------------------------------
#  1.2  Monte Carlo
# ----------------------------------------------------------------------------

def mc_european_call(S0, K, T, r, q, sigma, n_paths, seed=42):
    """Call européen par Monte Carlo (S_T simulé exactement). Retourne (prix, erreur standard)."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_paths)
    ST = S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    X = np.exp(-r * T) * np.maximum(ST - K, 0.0)
    return X.mean(), X.std(ddof=1) / np.sqrt(n_paths)


# ----------------------------------------------------------------------------
#  1.3  Recherche de zéro et volatilité implicite
# ----------------------------------------------------------------------------

@dataclass
class ResultatZero:
    """Résultat d'un algorithme de recherche de zéro."""
    racine: float
    iterations: int
    evaluations: int                               # appels à f (et à f' pour Newton)
    converge: bool
    historique: list = field(default_factory=list)  # meilleure estimation après chaque itération


class _Compteur:
    """Enveloppe une fonction pour compter ses appels."""
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, x):
        self.n += 1
        return self.f(x)


def bisection(f, a, b, tol=1e-10, maxit=200):
    """Garde un encadrement [a, b] avec f(a) f(b) < 0 et le coupe en deux. Convergence linéaire garantie."""
    f = _Compteur(f)
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("pas de changement de signe sur [a, b]")
    hist = []
    for it in range(1, maxit + 1):
        m = 0.5 * (a + b)
        fm = f(m)
        if fa * fm <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
        hist.append(0.5 * (a + b))
        if b - a < 2 * tol or fm == 0:
            return ResultatZero(0.5 * (a + b), it, f.n, True, hist)
    return ResultatZero(0.5 * (a + b), maxit, f.n, False, hist)


def secante(f, x0, x1, tol=1e-10, maxit=200):
    """Newton avec la pente entre les deux derniers points. Ordre ~1,62, aucune garantie."""
    f = _Compteur(f)
    f0, f1 = f(x0), f(x1)
    hist = []
    for it in range(1, maxit + 1):
        if f1 == f0:
            return ResultatZero(x1, it, f.n, False, hist)
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        if not np.isfinite(x2) or x2 <= 0:         # sigma doit rester positif
            return ResultatZero(x2, it, f.n, False, hist)
        x0, f0, x1 = x1, f1, x2
        f1 = f(x1)
        hist.append(x1)
        if abs(x1 - x0) < tol or f1 == 0:
            return ResultatZero(x1, it, f.n, True, hist)
    return ResultatZero(x1, maxit, f.n, False, hist)


def dekker(f, a, b, tol=1e-10, maxit=200):
    """Encadrement + pas de sécante ; si la sécante sort de [b, milieu], pas de bissection (Dekker 1969)."""
    f = _Compteur(f)
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("pas de changement de signe sur [a, b]")
    if abs(fa) < abs(fb):                          # b = meilleure estimation, a = contre-point
        a, b, fa, fb = b, a, fb, fa
    b_prev, fb_prev = a, fa
    hist = []
    for it in range(1, maxit + 1):
        m = 0.5 * (a + b)
        s = b - fb * (b - b_prev) / (fb - fb_prev) if fb != fb_prev else m
        x = s if min(b, m) < s < max(b, m) else m  # sécante acceptée seulement entre b et le milieu
        b_prev, fb_prev = b, fb
        b, fb = x, f(x)
        if fa * fb > 0:                            # le contre-point doit garder le signe opposé
            a, fa = b_prev, fb_prev
        if abs(fa) < abs(fb):
            a, b, fa, fb = b, a, fb, fa
        hist.append(b)
        if abs(b - a) < 2 * tol or fb == 0:
            return ResultatZero(b, it, f.n, True, hist)
    return ResultatZero(b, maxit, f.n, False, hist)


def newton(f, fprime, x0, tol=1e-10, maxit=200):
    """x <- x - f(x)/f'(x). Ordre 2, mais diverge si f' est minuscule (Vega des options très hors de la monnaie)."""
    n_eval = 0
    x, hist = x0, []
    for it in range(1, maxit + 1):
        fx, dfx = f(x), fprime(x)
        n_eval += 2
        step = fx / dfx if dfx != 0 else np.inf
        x = x - step
        if not np.isfinite(x) or x <= 0:
            return ResultatZero(x, it, n_eval, False, hist)
        hist.append(x)
        if abs(step) < tol:
            return ResultatZero(x, it, n_eval, True, hist)
    return ResultatZero(x, maxit, n_eval, False, hist)


def iqi(f, x0, x1, x2, tol=1e-10, maxit=200):
    """Interpolation quadratique inverse : parabole x = g(y) par trois points, évaluée en y = 0. Ordre ~1,84."""
    f = _Compteur(f)
    f0, f1, f2 = f(x0), f(x1), f(x2)
    hist = []
    for it in range(1, maxit + 1):
        if len({f0, f1, f2}) < 3:
            return ResultatZero(x2, it, f.n, False, hist)
        x3 = (x0 * f1 * f2 / ((f0 - f1) * (f0 - f2)) + x1 * f0 * f2 / ((f1 - f0) * (f1 - f2))
              + x2 * f0 * f1 / ((f2 - f0) * (f2 - f1)))
        if not np.isfinite(x3) or x3 <= 0:
            return ResultatZero(x3, it, f.n, False, hist)
        x0, f0, x1, f1, x2 = x1, f1, x2, f2, x3
        f2 = f(x2)
        hist.append(x2)
        if abs(x2 - x1) < tol or f2 == 0:
            return ResultatZero(x2, it, f.n, True, hist)
    return ResultatZero(x2, maxit, f.n, False, hist)


def brent(f, a, b, tol=1e-10, maxit=200):
    """Brent (1973) : encadrement + IQI (ou sécante), repli sur la bissection si le pas proposé est mauvais.
    Version de Numerical Recipes (zbrent)."""
    eps = np.finfo(float).eps
    f = _Compteur(f)
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("pas de changement de signe sur [a, b]")
    c, fc = b, fb
    d = e = b - a
    hist = []
    for it in range(1, maxit + 1):
        if fb * fc > 0:                            # c = contre-point de signe opposé à b
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):                      # b = meilleure estimation
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2 * eps * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0:
            hist.append(b)
            return ResultatZero(b, it, f.n, True, hist)
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:                             # deux points : sécante
                p, qq = 2 * xm * s, 1 - s
            else:                                  # trois points : IQI
                qq, rr = fa / fc, fb / fc
                p = s * (2 * xm * qq * (qq - rr) - (b - a) * (rr - 1))
                qq = (qq - 1) * (rr - 1) * (s - 1)
            if p > 0:
                qq = -qq
            p = abs(p)
            if 2 * p < min(3 * xm * qq - abs(tol1 * qq), abs(e * qq)):
                e, d = d, p / qq                   # interpolation acceptée
            else:
                d = e = xm                         # bissection
        else:
            d = e = xm
        a, fa = b, fb
        b += d if abs(d) > tol1 else math.copysign(tol1, xm)
        fb = f(b)
        hist.append(b)
    return ResultatZero(b, maxit, f.n, False, hist)


def implied_vol(price, S0, K, T, r, q, option="call", lo=1e-4, hi=5.0):
    """Volatilité implicite par Brent (scipy.optimize.brentq). nan si le prix viole les bornes d'arbitrage."""
    f = lambda s: bs_price(S0, K, T, r, q, s, option) - price
    try:
        return brentq(f, lo, hi, xtol=1e-12)
    except ValueError:
        return np.nan


# ----------------------------------------------------------------------------
#  1.4  Pricer Phoenix vectorisé et coupon d'équilibre
# ----------------------------------------------------------------------------

def phoenix_pv_components(S, S0, obs_times, r, ac_barrier, cpn_barrier, prot_barrier, memoire=True):
    """Version vectorisée de phoenix_une_trajectoire sur une matrice S (n_paths, n_obs).
    memoire=False : un coupon manqué est perdu (Partie 5).

    Retourne (A, B) par trajectoire : A = valeur actuelle du capital, B = valeur actuelle du nombre de coupons.
    Valeur de chaque trajectoire pour un coupon c par période : A + c * B.
    """
    if not ac_barrier >= cpn_barrier >= prot_barrier:
        raise ValueError("il faut B_a >= B_c >= B_p")
    n_paths, n_obs = S.shape
    perf = S / S0
    alive = np.ones(n_paths, dtype=bool)
    missed = np.zeros(n_paths)
    A = np.zeros(n_paths)
    B = np.zeros(n_paths)
    for i, t in enumerate(obs_times):
        df = np.exp(-r * t)
        p = perf[:, i]
        called = alive & (p >= ac_barrier)
        pays = alive & (p >= cpn_barrier)
        B += np.where(pays, (1.0 + missed) * df, 0.0)
        if memoire:
            missed = np.where(pays, 0.0, np.where(alive, missed + 1.0, missed))
        A += np.where(called, df, 0.0)
        alive &= ~called
        if i == n_obs - 1:                         # maturité : trajectoires jamais rappelées
            A += np.where(alive & (p >= prot_barrier), df, 0.0)
            A += np.where(alive & (p < prot_barrier), df * p, 0.0)
    return A, B


def fair_coupon(A, B):
    """Coupon par période c* tel que E[A] + c* E[B] = 1 (émission au pair)."""
    return (1.0 - A.mean()) / B.mean()


def fair_coupon_ci(A, B, niveau=0.95):
    """c* et la demi-largeur de son intervalle de confiance (méthode delta).

    c* = (1 - mean(A)) / mean(B) est un ratio d'estimateurs. Au premier ordre,
    c_hat - c* ~ -[(mean(A) - E[A]) + c* (mean(B) - E[B])] / E[B],
    donc écart-type(c_hat) ~ std(A + c* B) / (E[B] sqrt(N)).
    """
    c = fair_coupon(A, B)
    se = (A + c * B).std(ddof=1) / (B.mean() * np.sqrt(len(A)))
    return c, norm.ppf(0.5 + niveau / 2) * se


def phoenix_bs(S0, r, q, sigma, obs_times=DATES_OBS, barriers=BARRIERES, n_paths=200_000, seed=42):
    """Phoenix sous Black-Scholes à volatilité plate. Retourne dict(c, ic, A, B) (coupon par période)."""
    S = simulate_gbm_paths(S0, r, q, sigma, obs_times, n_paths, seed=seed)
    A, B = phoenix_pv_components(S, S0, obs_times, r, *barriers)
    c, ic = fair_coupon_ci(A, B)
    return dict(c=c, ic=ic, A=A.mean(), B=B.mean())


# ############################################################################
#  PARTIE 2 — Le modèle de Heston
# ############################################################################

# ----------------------------------------------------------------------------
#  2.2  Fonction caractéristique et prix des options européennes
# ----------------------------------------------------------------------------

# Grille d'intégration fixe (Gauss-Legendre, 256 noeuds sur [0, 200]) : vectorisée, rapide pour la calibration.
U_MAX, N_NODES = 200.0, 256
_x, _w = np.polynomial.legendre.leggauss(N_NODES)
_U = 0.5 * U_MAX * (_x + 1.0)
_W = 0.5 * U_MAX * _w


def heston_cf(u, T, S0, r, q, v0, kappa, theta, xi, rho):
    """phi(u) = E^Q[exp(i u ln S_T)], formulation « little trap » (Albrecher et al. 2007) :
    même fonction que Heston (1993), sans saut de branche du logarithme complexe pour T grand."""
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b**2 + xi**2 * (iu + u**2))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = kappa * theta / xi**2 * ((b - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    D = (b - d) / xi**2 * (1.0 - e) / (1.0 - g * e)
    return np.exp(iu * (np.log(S0) + (r - q) * T) + C + D * v0)


def heston_call(S0, K, T, r, q, v0, kappa, theta, xi, rho):
    """Call européen (K scalaire ou tableau) par Gil-Pelaez : C = S0 e^{-qT} P1 - K e^{-rT} P2,
    P2 = 1/2 + 1/pi int_0^inf Re[e^{-iu lnK} phi(u) / (iu)] du,
    P1 = 1/2 + 1/pi int_0^inf Re[e^{-iu lnK} phi(u-i) / (iu F)] du."""
    K = np.atleast_1d(np.asarray(K, dtype=float))
    F = S0 * np.exp((r - q) * T)
    args = (T, S0, r, q, v0, kappa, theta, xi, rho)
    phi2 = heston_cf(_U, *args)
    phi1 = heston_cf(_U - 1j, *args) / F
    kernel = np.exp(-1j * np.outer(np.log(K), _U)) / (1j * _U)         # (n_K, n_noeuds)
    P1 = 0.5 + (kernel * phi1).real @ _W / np.pi
    P2 = 0.5 + (kernel * phi2).real @ _W / np.pi
    call = S0 * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2
    return call if call.size > 1 else call[0]


def heston_put(S0, K, T, r, q, v0, kappa, theta, xi, rho):
    """Put par parité call-put : P = C - S0 e^{-qT} + K e^{-rT}."""
    K = np.asarray(K, dtype=float)
    return heston_call(S0, K, T, r, q, v0, kappa, theta, xi, rho) - S0 * np.exp(-q * T) + K * np.exp(-r * T)


def smile(p, K, T, S0=S0_REF, r=R_REF, q=Q_REF):
    """Volatilités implicites Black-Scholes des prix Heston, maturité T, strikes K."""
    K = np.atleast_1d(np.asarray(K, float))
    prix = np.atleast_1d(heston_call(S0, K, T, r, q, *p))
    return np.array([implied_vol(c, S0, k, T, r, q) for c, k in zip(prix, K)])


def iv_surface(p, K, T, S0=S0_REF, r=R_REF, q=Q_REF):
    """Nappe de volatilité implicite, matrice (len(T), len(K))."""
    return np.array([smile(p, K, t, S0, r, q) for t in T])


# ----------------------------------------------------------------------------
#  2.3  Calibration
# ----------------------------------------------------------------------------

LOWER = np.array([1e-4, 0.05, 1e-4, 0.05, -0.99])   # bornes (v0, kappa, theta, xi, rho)
UPPER = np.array([1.00, 10.0, 1.00, 2.00, 0.99])


def make_surface(S0, r, q, params, strikes, maturities, noise_vol=0.0, seed=0):
    """Nappe « de marché » SYNTHÉTIQUE : prix Heston -> vols implicites (+ bruit gaussien en vol) -> prix BS.
    Retourne un dict de tableaux à plat (K, T, iv, price)."""
    rng = np.random.default_rng(seed)
    K_all, T_all, iv_all = [], [], []
    for T in maturities:
        for K, c in zip(strikes, heston_call(S0, strikes, T, r, q, *params)):
            K_all.append(K)
            T_all.append(T)
            iv_all.append(implied_vol(c, S0, K, T, r, q))
    iv = np.array(iv_all) + noise_vol * rng.standard_normal(len(iv_all))
    K_all, T_all = np.array(K_all), np.array(T_all)
    price = np.array([bs_price(S0, k, t, r, q, s) for k, t, s in zip(K_all, T_all, iv)])
    return {"K": K_all, "T": T_all, "iv": iv, "price": price}


def model_prices(params, S0, r, q, K, T):
    """Prix Heston aux points (K, T) d'une nappe (un appel vectorisé par maturité)."""
    out = np.empty_like(K)
    for t in np.unique(T):
        m = T == t
        out[m] = heston_call(S0, K[m], t, r, q, *params)
    return out


def residuals(params, S0, r, q, surf, vega):
    """Écart de prix divisé par le Vega BS ~ écart de volatilité implicite (premier ordre)."""
    return (model_prices(params, S0, r, q, surf["K"], surf["T"]) - surf["price"]) / vega


@dataclass
class ResultatCalib:
    """Résultat d'une calibration (méthodes comparées en 2.3)."""
    methode: str
    params: np.ndarray
    rmse: float                                    # RMSE des résidus prix/Vega ~ écart de vol (fraction)
    evaluations: int                               # pricings de la nappe entière, Jacobien numérique compris
    temps: float                                   # secondes
    arret: str = ""                                # critère d'arrêt de la méthode globale (ou du LSQ seul)
    historique: np.ndarray = field(default_factory=lambda: np.empty(0))  # meilleure RMSE après chaque évaluation
    chrono: np.ndarray = field(default_factory=lambda: np.empty(0))      # temps écoulé (s) à chaque évaluation


class _ObjectifCalib:
    """Résidus pondérés par le Vega, avec comptage des évaluations, instant de chaque évaluation
    et mémoire de la meilleure RMSE."""
    def __init__(self, S0, r, q, surf):
        self.args = (S0, r, q, surf, bs_vega(S0, surf["K"], surf["T"], r, q, surf["iv"]))
        self.meilleure, self.instants = [], []
        self.t0 = time.perf_counter()

    def residus(self, x):                          # vecteur, pour least_squares
        e = residuals(x, *self.args)
        rmse = np.sqrt(np.mean(e**2))
        rmse = rmse if np.isfinite(rmse) else np.inf
        self.meilleure.append(min(rmse, self.meilleure[-1]) if self.meilleure else rmse)
        self.instants.append(time.perf_counter() - self.t0)
        return e

    def perte(self, x):                            # scalaire (= RMSE²), pour CMA-ES
        m = np.mean(self.residus(x)**2)
        return m if np.isfinite(m) else 1e6


def calibrer(S0, r, q, surf, methode="lsq", x0=None, seed=42, lower=LOWER, upper=UPPER, maxiter=300):
    """Calibration de Heston par l'une des méthodes :
    "lsq"   moindres carrés bornés (TRF), local, nécessite x0 ;
    "cmaes" CMA-ES (librairie cma), globale, dans l'espace normalisé [0, 1]^5, départ x0 ou centre du pavé ;
    "cmaes+lsq" : CMA-ES, puis un polissage LSQ depuis son meilleur point."""
    globale, _, polir = methode.partition("+")
    if globale == "cmaes":
        import cma                                 # import local, avant le chrono : le reste du module marche sans cma
    obj = _ObjectifCalib(S0, r, q, surf)
    t0 = obj.t0
    if globale == "lsq":
        res = least_squares(obj.residus, x0, bounds=(lower, upper), x_scale="jac",
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=500)
        x, arret = res.x, res.message
    elif globale == "cmaes":
        largeur = upper - lower                    # normalisation : kappa (0,05 à 10) et v0 (1e-4 à 1) au même pas
        z0 = 0.5 * np.ones(len(lower)) if x0 is None else (np.asarray(x0) - lower) / largeur
        es = cma.CMAEvolutionStrategy(z0, 0.3, {"bounds": [0, 1], "seed": seed, "maxiter": maxiter,
                                                "tolfun": 1e-14, "tolx": 1e-10, "verbose": -9})
        es.optimize(lambda z: obj.perte(lower + np.asarray(z) * largeur))
        x, arret = lower + es.result.xbest * largeur, ", ".join(es.stop())
    else:
        raise ValueError(f"méthode inconnue : {methode}")
    if polir == "lsq":
        x = least_squares(obj.residus, x, bounds=(lower, upper), x_scale="jac",
                          xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=500).x
    temps = time.perf_counter() - t0
    rmse = np.sqrt(np.mean(residuals(x, *obj.args)**2))
    return ResultatCalib(methode, np.asarray(x), rmse, len(obj.meilleure), temps, arret,
                         np.array(obj.meilleure), np.array(obj.instants))


def surface_ivs(params, S0, r, q, K, T):
    """Vols implicites du modèle aux mêmes points (K, T) que la nappe."""
    prices = model_prices(params, S0, r, q, K, T)
    return np.array([implied_vol(c, S0, k, t, r, q) for c, k, t in zip(prices, K, T)])


# Palette catégorielle fixe (ordre imposé, jamais recyclé) : la couleur suit l'entité d'un graphique à l'autre.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
METHODES = {"lsq": ("LSQ", PALETTE[0]), "cmaes": ("CMA-ES", PALETTE[2]), "cmaes+lsq": ("CMA-ES + LSQ", PALETTE[4])}


def style_axes(ax):
    """Axes discrets : grille légère, pas de cadre haut/droit."""
    ax.grid(True, color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_comparaison_calibration(runs, rmse_min=None):
    """runs : {méthode: [ResultatCalib, ...]} (une calibration par graine ou par départ).
    Gauche : meilleure RMSE en fonction du nombre d'évaluations, premier run de chaque méthode.
    Droite : coût total de chaque méthode, évaluations (barres pleines, axe gauche) et secondes (barres hachurées,
    axe droit) ; barre = médiane, points = chaque run."""
    from matplotlib.patches import Patch
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.6))
    for m, liste in runs.items():
        lab, col = METHODES[m]
        c = liste[0]
        ls = "--" if "+" in m else "-"
        ax0.loglog(np.arange(1, c.evaluations + 1), 100 * c.historique, ls, c=col, lw=1.5, label=lab)
    if rmse_min is not None:
        ax0.axhline(100 * rmse_min, c="#52514e", ls=":", lw=1, label="minimum atteint")
    ax0.set_xlabel("évaluations de la nappe"); ax0.set_ylabel("meilleure RMSE (pt de vol)"); style_axes(ax0)
    ax0.set_title("Convergence en nombre d'évaluations"); ax0.legend(frameon=False)

    ax2 = ax1.twinx()
    labs, l = [METHODES[m][0] for m in runs], 0.36
    for i, (m, liste) in enumerate(runs.items()):
        col = METHODES[m][1]
        for ax, attr, dx, fmt in [(ax1, "evaluations", -l / 2, "{:.0f}"), (ax2, "temps", l / 2, "{:.1f} s")]:
            vals = np.array([getattr(c, attr) for c in liste], dtype=float)
            med = np.median(vals)
            if attr == "evaluations":
                ax.bar(i + dx, med, width=l, color=col, alpha=0.85)
            else:
                ax.bar(i + dx, med, width=l, facecolor="white", edgecolor=col, hatch="///", lw=1.2)
            ax.plot(i + dx + np.linspace(-0.08, 0.08, len(vals)), vals, "o", ms=3, mfc="white", mec="#0b0b0b", mew=0.7)
            ax.annotate(fmt.format(med), (i + dx, vals.max()), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=8)
    ax1.set_yscale("log"); ax2.set_yscale("log")
    bas, haut = 0.5 * ax1.get_ylim()[0], 2.5 * ax1.get_ylim()[1]
    ax1.set_ylim(bas, haut)
    t_med = [np.median([c.temps for c in liste]) / np.median([c.evaluations for c in liste]) for liste in runs.values()]
    ax2.set_ylim(bas * np.median(t_med), haut * np.median(t_med))  # même échelle log : temps par évaluation ~ constant
    ax1.set_xticks(range(len(labs))); ax1.set_xticklabels(labs)
    ax1.set_ylabel("évaluations de la nappe (échelle log)"); ax2.set_ylabel("temps de calcul en secondes (échelle log)")
    style_axes(ax1); ax2.spines["top"].set_visible(False)
    ax1.legend(handles=[Patch(color="#8a8984", alpha=0.85, label="évaluations (axe gauche)"),
                        Patch(facecolor="white", edgecolor="#8a8984", hatch="///", label="temps (axe droit)")],
               frameon=False, loc="upper center", fontsize=8)
    ax1.set_title("Coût total (barre = médiane, points = runs)")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
#  2.4  Simulation : Euler à troncature complète, QE, QE-M
# ----------------------------------------------------------------------------

def _time_grid(obs_times, dt_max):
    """Grille de simulation contenant exactement les dates d'observation.
    Retourne (pas de temps, indices des dates d'observation dans la grille)."""
    dts, obs_idx, k, prev = [], [], 0, 0.0
    for t in np.asarray(obs_times, dtype=float):
        n_sub = int(np.ceil((t - prev) / dt_max - 1e-12))
        dts += [(t - prev) / n_sub] * n_sub
        k += n_sub
        obs_idx.append(k - 1)
        prev = t
    return np.array(dts), np.array(obs_idx)


def simulate_heston_paths(S0, r, q, v0, kappa, theta, xi, rho, obs_times, n_paths,
                          dt_max=1 / 52, scheme="qe-m", seed=42):
    """Trajectoires de Heston sous Q aux dates d'observation. Retourne (S_obs, v_obs), matrices (n_paths, n_obs).

    Les trois schémas partagent la même mise à jour de ln S (forme exacte, intégrale de v par trapèze, cf. rapport 2.4) ;
    seul le tirage de v' change.
    scheme = "euler" : v' par Euler à troncature complète (v+ = max(v, 0) dans les coefficients). Dans l'intégrale de v,
                       v et v' sont remplacés par leurs parties positives. v_obs est la variable du schéma, NON tronquée :
                       elle peut être négative (artefact de discrétisation, impossible dans le modèle continu).
    scheme = "qe"    : v' par le schéma Quadratic-Exponential d'Andersen.
    scheme = "qe-m"  : QE + correction de martingale (Andersen 2008, §4.3.3) : E[S_{t+dt} | S_t, v_t] = S_t e^{(r-q)dt}.
    """
    if scheme not in ("euler", "qe", "qe-m"):
        raise ValueError("scheme doit valoir 'euler', 'qe' ou 'qe-m'")
    rng = np.random.default_rng(seed)
    dts, obs_idx = _time_grid(obs_times, dt_max)
    lnS = np.full(n_paths, np.log(S0))
    v = np.full(n_paths, float(v0))
    S_obs = np.empty((n_paths, len(obs_idx)))
    v_obs = np.empty_like(S_obs)
    j = 0
    for k, dt in enumerate(dts):
        if scheme == "euler":
            Zv = rng.standard_normal(n_paths)
            vp = np.maximum(v, 0.0)
            v_new = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * Zv
            I = 0.5 * dt * (vp + np.maximum(v_new, 0.0))                     # intégrale de v par trapèze
            Zs = rng.standard_normal(n_paths)                                  # aléa indépendant de celui de v
            lnS = (lnS + (r - q) * dt - 0.5 * I + rho / xi * (v_new - v - kappa * theta * dt + kappa * I)
                   + np.sqrt(1 - rho**2) * np.sqrt(I) * Zs)
            v = v_new
        else:
            lnS, v = _qe_step(lnS, v, dt, r, q, kappa, theta, xi, rho, rng,
                              martingale_correction=(scheme == "qe-m"))
        if j < len(obs_idx) and k == obs_idx[j]:
            S_obs[:, j] = np.exp(lnS)
            v_obs[:, j] = v
            j += 1
    return S_obs, v_obs


def _qe_step(lnS, v, dt, r, q, kappa, theta, xi, rho, rng, martingale_correction, psi_c=1.5):
    """Un pas du schéma QE : v' par appariement des deux premiers moments du CIR, puis ln S (K0..K4 du rapport)."""
    n = v.size
    ekt = np.exp(-kappa * dt)
    # 1) Moyenne et variance conditionnelles exactes de v' sachant v (processus CIR)
    m = theta + (v - theta) * ekt
    s2 = v * xi**2 * ekt / kappa * (1 - ekt) + theta * xi**2 / (2 * kappa) * (1 - ekt) ** 2
    psi = s2 / m**2
    # 2) Tirage de v' : branche quadratique (psi <= psi_c) ou exponentielle avec masse en 0
    Zv = rng.standard_normal(n)
    U = rng.uniform(size=n)
    quad = psi <= psi_c
    psi_q = np.where(quad, psi, 1.0)                    # évite des divisions inutiles hors branche
    b2 = np.maximum(2 / psi_q - 1 + np.sqrt(2 / psi_q) * np.sqrt(2 / psi_q - 1), 0.0)
    a = m / (1 + b2)
    p = np.where(quad, 0.5, (psi - 1) / (psi + 1))      # masse en 0 de la branche exponentielle
    beta = (1 - p) / m
    v_quad = a * (np.sqrt(b2) + Zv) ** 2
    v_exp = np.where(U <= p, 0.0, np.log((1 - p) / np.maximum(1 - U, 1e-300)) / beta)
    v_new = np.where(quad, v_quad, v_exp)
    # 3) ln S : intégrale de v par trapèze, terme en dW^v exprimé via (v' - v)
    g1 = g2 = 0.5
    K0 = -rho * kappa * theta / xi * dt
    K1 = g1 * dt * (kappa * rho / xi - 0.5) - rho / xi
    K2 = g2 * dt * (kappa * rho / xi - 0.5) + rho / xi
    K3 = g1 * dt * (1 - rho**2)
    K4 = g2 * dt * (1 - rho**2)
    if martingale_correction:
        # K0* tel que E[exp(K0* + K1 v + K2 v' + (K3 v + K4 v')/2)] = 1 (fonction génératrice de v')
        Am = K2 + 0.5 * K4
        with np.errstate(divide="ignore", invalid="ignore"):
            mgf_q = np.exp(Am * b2 * a / (1 - 2 * Am * a)) / np.sqrt(1 - 2 * Am * a)
            mgf_e = p + beta * (1 - p) / (beta - Am)
        mgf = np.where(quad, mgf_q, mgf_e)
        ok = np.where(quad, Am < 1 / (2 * a), Am < beta) & np.isfinite(mgf) & (mgf > 0)
        K0v = np.where(ok, -np.log(np.where(ok, mgf, 1.0)) - (K1 + 0.5 * K3) * v, K0)
    else:
        K0v = K0
    Zs = rng.standard_normal(n)
    lnS = lnS + (r - q) * dt + K0v + K1 * v + K2 * v_new + np.sqrt(K3 * v + K4 * v_new) * Zs
    return lnS, v_new


# ----------------------------------------------------------------------------
#  2.5  Phoenix sous Heston
# ----------------------------------------------------------------------------

def phoenix_heston(S0, r, q, params, obs_times=DATES_OBS, barriers=BARRIERES, n_paths=200_000,
                   dt_max=1 / 52, scheme="qe-m", seed=42):
    """Phoenix sous Heston. Retourne dict(c, ic, A, B) (coupon par période et demi-largeur de l'IC à 95 %)."""
    S, _ = simulate_heston_paths(S0, r, q, *params, obs_times, n_paths, dt_max=dt_max, scheme=scheme, seed=seed)
    A, B = phoenix_pv_components(S, S0, obs_times, r, *barriers)
    c, ic = fair_coupon_ci(A, B)
    return dict(c=c, ic=ic, A=A.mean(), B=B.mean())


# ----------------------------------------------------------------------------
#  2 (annexe)  Effet des paramètres : loi des log-rendements et visualisations
# ----------------------------------------------------------------------------

C_REF, C_NEW = "#8a8f98", "#d95f02"                # référence en gris, jeu modifié en orange
_PALETTE = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]


def feller_label(p):
    v0, kappa, theta, xi, rho = p
    return f"Feller {'OK' if 2*kappa*theta >= xi**2 else 'violée'} ({2*kappa*theta:.3f} vs xi²={xi**2:.3f})"


def log_return_density(p, T, x, S0=S0_REF, r=R_REF, q=Q_REF):
    """Densité de x = ln(S_T/F) par inversion de Fourier : f(x) = 1/pi int_0^inf Re[e^{-iux} phi_x(u)] du."""
    x = np.asarray(x, float)
    phi = heston_cf(_U, T, S0, r, q, *p) * np.exp(-1j * _U * (np.log(S0) + (r - q) * T))
    return (np.exp(-1j * np.outer(x, _U)) * phi).real @ _W / np.pi


def _sd0(p, T):
    """Écart-type approché de ln(S_T/F) (variance moyenne attendue sur [0, T]), pour dimensionner les grilles."""
    v0, kappa, theta = p[:3]
    return np.sqrt((theta + (v0 - theta) * (1 - np.exp(-kappa * T)) / (kappa * T)) * T)


def density_stats(p, T, S0=S0_REF, r=R_REF, q=Q_REF):
    """(écart-type, skewness, kurtosis en excès) de ln(S_T/F), par quadrature de la densité."""
    x = np.linspace(-10 * _sd0(p, T), 10 * _sd0(p, T), 4001)
    f = log_return_density(p, T, x, S0, r, q)
    m = np.trapezoid(x * f, x)
    var = np.trapezoid((x - m) ** 2 * f, x)
    sk = np.trapezoid((x - m) ** 3 * f, x) / var**1.5
    ku = np.trapezoid((x - m) ** 4 * f, x) / var**2 - 3
    return np.sqrt(var), sk, ku


def plot_smile_rho_xi(base=HESTON_REF, T=1.0, Kg=np.linspace(60, 140, 41), S0=S0_REF, r=R_REF, q=Q_REF):
    """Smile à T : rho pilote la pente (skew), xi la courbure. Retourne la figure."""
    v0, kappa, theta, xi, rho = base
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for rh in [-0.7, 0.0, 0.7]:
        ax[0].plot(Kg, 100 * smile((v0, kappa, theta, xi, rh), Kg, T, S0, r, q), label=f"ρ = {rh}")
    for x in [0.2, 0.5, 1.0]:
        ax[1].plot(Kg, 100 * smile((v0, kappa, theta, x, 0.0), Kg, T, S0, r, q), label=f"ξ = {x} (ρ = 0)")
    for a, t in zip(ax, ["ρ pilote la pente (skew)", "ξ pilote la courbure (smile)"]):
        a.axhline(100 * np.sqrt(theta), ls=":", c="grey")
        a.set_title(t); a.set_xlabel("strike K"); a.set_ylabel(f"vol implicite {T:g} an (%)"); a.legend()
    fig.tight_layout()
    return fig


def plot_scan_parametre(nom, valeurs, base=HESTON_REF, T=1.0, K_range=(60, 140), S0=S0_REF, r=R_REF, q=Q_REF):
    """Fait varier UN paramètre (nom parmi PARAM_NAMES) : smile + densité des log-rendements (linéaire, log)."""
    i = PARAM_NAMES.index(nom)
    Kg = np.linspace(*K_range, 41)
    ps = [tuple(val if j == i else b for j, b in enumerate(base)) for val in valeurs]
    xs = np.linspace(-6 * max(_sd0(p, T) for p in ps), 6 * max(_sd0(p, T) for p in ps), 700)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for c, val, p in zip(_PALETTE, valeurs, ps):
        sd, sk, ku = density_stats(p, T, S0, r, q)
        ax[0].plot(Kg, 100 * smile(p, Kg, T, S0, r, q), c=c, label=f"{nom}={val}  (skew {sk:+.2f}, kurt {ku:+.2f})")
        f = log_return_density(p, T, xs, S0, r, q)
        ax[1].plot(xs, f, c=c); ax[2].plot(xs, f, c=c)
    ax[0].legend(fontsize=7); ax[0].set_xlabel("strike K"); ax[0].set_ylabel(f"IV T={T:g} (%)")
    ax[0].set_title(f"Smile — effet de {nom}")
    ax[1].set_title("Loi de ln(S_T/F)"); ax[2].set_yscale("log"); ax[2].set_ylim(1e-4, None)
    ax[2].set_title("idem, échelle log (queues)")
    for a in ax[1:]:
        a.set_xlabel("log-rendement")
    fig.tight_layout()
    return fig


SCAN_PARAMETRES = {"rho": [-0.9, -0.7, 0.0, 0.7], "xi": [0.2, 0.5, 1.0], "kappa": [0.5, 1.5, 5.0],
                   "theta": [0.02, 0.04, 0.08], "v0": [0.02, 0.04, 0.08]}
_SYMBOLES = {"v0": "$v_0$", "kappa": "$\\kappa$", "theta": "$\\theta$", "xi": "$\\xi$", "rho": "$\\rho$"}


def plot_effet_parametres(base=HESTON_REF, T=1.0, scan=SCAN_PARAMETRES, K_range=(60, 140), S0=S0_REF, r=R_REF, q=Q_REF):
    """Synthèse de l'effet des paramètres (rapport 2.2) : un panneau de smile à T par paramètre (les autres restent à
    `base`), et un 6e panneau avec la loi de ln(S_T/F) en échelle log quand rho varie (lien skew <-> queue gauche)."""
    Kg = np.linspace(*K_range, 41)
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, nom in zip(axs.flat, ["rho", "xi", "kappa", "theta", "v0"]):
        i = PARAM_NAMES.index(nom)
        for c, val in zip(_PALETTE, scan[nom]):
            p = tuple(val if j == i else b for j, b in enumerate(base))
            ref = np.isclose(val, base[i])
            ax.plot(Kg, 100 * smile(p, Kg, T, S0, r, q), c="#0b0b0b" if ref else c, lw=2.2 if ref else 1.5,
                    label=f"{_SYMBOLES[nom]} = {val}" + (" (réf.)" if ref else ""))
        ax.set_title(f"Smile à {T:g} an : effet de {_SYMBOLES[nom]}"); ax.set_xlabel("strike (% de $S_0$)")
        ax.set_ylabel("vol implicite (%)"); style_axes(ax); ax.legend(frameon=False, fontsize=8)
    ax = axs.flat[5]
    ps = [tuple(val if j == 4 else b for j, b in enumerate(base)) for val in scan["rho"]]
    s = max(_sd0(p, T) for p in ps)
    xs = np.linspace(-5 * s, 4 * s, 600)
    for c, val, p in zip(_PALETTE, scan["rho"], ps):
        ref = np.isclose(val, base[4])
        ax.plot(xs, log_return_density(p, T, xs, S0, r, q), c="#0b0b0b" if ref else c, lw=2.2 if ref else 1.5,
                label=f"$\\rho$ = {val}" + (" (réf.)" if ref else ""))
    ax.set_yscale("log"); ax.set_ylim(1e-3, None)
    ax.set_title(f"Loi de $\\ln(S_T/F)$ à {T:g} an selon $\\rho$ (échelle log)"); ax.set_xlabel("log-rendement")
    ax.set_ylabel("densité"); style_axes(ax); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_nappe_distribution(v0=0.04, kappa=1.5, theta=0.04, xi=0.5, rho=-0.7, T_dist=1.0, ref=HESTON_REF,
                            K_range=(60, 140), T_range=(0.25, 2.0), nK=25, nT=10, elev=22, azim=-60,
                            S0=S0_REF, r=R_REF, q=Q_REF):
    """Nappe IV(K, T) en 3D + loi des log-rendements et smile à T_dist, pour des paramètres explicites.
    Si les paramètres diffèrent de `ref`, la référence est tracée en filaire gris / pointillés."""
    p = (v0, kappa, theta, xi, rho)
    K, T = np.linspace(*K_range, nK), np.linspace(*T_range, nT)
    KK, TT = np.meshgrid(K, T)
    show_ref = ref is not None and tuple(ref) != p
    fig = plt.figure(figsize=(15, 6.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1], hspace=0.55, wspace=0.18)
    a3 = fig.add_subplot(gs[:, 0], projection="3d")
    a3.plot_surface(KK, TT, 100 * iv_surface(p, K, T, S0, r, q), cmap="viridis", alpha=0.85, edgecolor="none")
    if show_ref:
        a3.plot_wireframe(KK, TT, 100 * iv_surface(ref, K, T, S0, r, q), color=C_REF, lw=0.8, alpha=0.9)
    a3.set_xlabel("strike K"); a3.set_ylabel("maturité T (ans)"); a3.set_zlabel("vol implicite (%)")
    a3.view_init(elev=elev, azim=azim)
    a3.set_title("Nappe de vol implicite" + (" (filaire gris = référence)" if show_ref else ""))
    w = 6 * max(_sd0(p, T_dist), _sd0(ref, T_dist) if show_ref else 0)
    xs = np.linspace(-w, w, 700)
    f = log_return_density(p, T_dist, xs, S0, r, q)
    sd, sk, ku = density_stats(p, T_dist, S0, r, q)
    gauss = norm.pdf(xs, loc=np.trapezoid(xs * f, xs), scale=sd)
    ad, al, asm = (fig.add_subplot(gs[k, 1]) for k in range(3))
    for a in (ad, al):
        if show_ref:
            a.plot(xs, log_return_density(ref, T_dist, xs, S0, r, q), c=C_REF, ls="--", label="référence")
        a.plot(xs, f, c=C_NEW, label="paramètres choisis")
        a.plot(xs, gauss, c="k", lw=0.8, ls=":", label="gaussienne (même variance)")
        a.set_xlabel(f"log-rendement ln(S_T/F), T={T_dist:g} an")
    ad.set_ylabel("densité"); ad.legend(fontsize=7)
    ad.set_title(f"écart-type {100*sd:.1f} % | skewness {sk:+.2f} | kurtosis excès {ku:+.2f}", fontsize=9)
    al.set_yscale("log"); al.set_ylim(1e-4, None); al.set_ylabel("densité (log)")
    Kg = np.linspace(*K_range, 41)
    if show_ref:
        asm.plot(Kg, 100 * smile(ref, Kg, T_dist, S0, r, q), c=C_REF, ls="--")
    asm.plot(Kg, 100 * smile(p, Kg, T_dist, S0, r, q), c=C_NEW)
    asm.set_xlabel("strike K"); asm.set_ylabel(f"IV T={T_dist:g} (%)")
    fig.suptitle(f"v0={v0}  kappa={kappa}  theta={theta}  xi={xi}  rho={rho}   —   {feller_label(p)}", fontsize=11)
    plt.show()


def explorer_interactif(ref=HESTON_REF, **kw):
    """Curseurs ipywidgets (v0, kappa, theta, xi, rho, T_dist, azimut) qui redessinent plot_nappe_distribution.
    Recalcul au relâchement du curseur (continuous_update=False) : chaque tracé coûte environ 1 s."""
    import ipywidgets as W
    from IPython.display import display
    v0, kappa, theta, xi, rho = ref
    mk = lambda val, lo, hi, st, desc: W.FloatSlider(value=val, min=lo, max=hi, step=st, description=desc,
                                                     continuous_update=False, readout_format=".3f",
                                                     layout=W.Layout(width="420px"))
    sl = dict(v0=mk(v0, 0.005, 0.20, 0.005, "v0"), kappa=mk(kappa, 0.1, 8.0, 0.1, "kappa"),
              theta=mk(theta, 0.005, 0.20, 0.005, "theta"), xi=mk(xi, 0.1, 1.5, 0.05, "xi"),
              rho=mk(rho, -0.95, 0.95, 0.05, "rho"), T_dist=mk(1.0, 0.25, 2.0, 0.25, "T_dist"),
              azim=mk(-60, -180, 180, 10, "azimut"))
    reset = W.Button(description="Réinitialiser (référence)")

    def _reset(_):
        for k, val in zip(PARAM_NAMES, ref):
            sl[k].value = val
    reset.on_click(_reset)
    out = W.interactive_output(lambda **a: plot_nappe_distribution(ref=ref, **a, **kw), sl)
    display(W.VBox([W.HBox([W.VBox([sl["v0"], sl["kappa"], sl["theta"]]),
                            W.VBox([sl["xi"], sl["rho"], sl["T_dist"]]),
                            W.VBox([sl["azim"], reset])]), out]))


# ############################################################################
#  PARTIE 3 — Couverture delta discrète, coûts de transaction, barrières
# ############################################################################

# ----------------------------------------------------------------------------
#  3.1  Grecques Black-Scholes et couverture d'une option vanille
# ----------------------------------------------------------------------------

def bs_delta(S0, K, T, r, q, sigma, option="call"):
    """Delta Black-Scholes dV/dS."""
    d1, _ = _d1_d2(S0, K, T, r, q, sigma)
    return np.exp(-q * T) * (norm.cdf(d1) if option == "call" else norm.cdf(d1) - 1.0)


def bs_gamma(S0, K, T, r, q, sigma):
    """Gamma Black-Scholes d2V/dS2 (identique pour call et put)."""
    d1, _ = _d1_d2(S0, K, T, r, q, sigma)
    return np.exp(-q * T) * norm.pdf(d1) / (S0 * sigma * np.sqrt(T))


def couverture_vanille(S, t, K, r, q, sigma_couv, option="call", cout=0.0, prime=None):
    """Vendeur d'une option européenne, couvert en delta Black-Scholes (vol sigma_couv) à chaque date de la grille t.

    S : trajectoires (n_paths, n + 1) aux dates t (t[0] = 0, t[-1] = échéance T).
    cout : coût proportionnel payé sur chaque achat ou vente d'actions (fraction du montant échangé).
    prime : prix encaissé en 0 (par défaut : prix BS à sigma_couv).
    Retourne dict(pnl, couts, pnl_gamma), actualisés en 0 :
        pnl       : P&L final du vendeur couvert ;
        couts     : coûts de transaction payés ;
        pnl_gamma : somme des termes 1/2 Gamma S^2 (sigma_couv^2 dt - (dS/S)^2), approximation pas à pas du P&L.
    """
    T, n = t[-1], len(t) - 1
    if prime is None:
        prime = bs_price(S[0, 0], K, T, r, q, sigma_couv, option)
    cash = np.full(S.shape[0], float(prime))
    delta_prec = np.zeros(S.shape[0])
    couts = np.zeros(S.shape[0])
    pnl_gamma = np.zeros(S.shape[0])
    for k in range(n):
        tau, dt = T - t[k], t[k + 1] - t[k]
        d = bs_delta(S[:, k], K, tau, r, q, sigma_couv, option)
        c_k = cout * np.abs(d - delta_prec) * S[:, k]
        cash -= (d - delta_prec) * S[:, k] + c_k                     # rééquilibrage au prix S_k
        couts += c_k * np.exp(-r * t[k])
        g = bs_gamma(S[:, k], K, tau, r, q, sigma_couv)
        rend = S[:, k + 1] / S[:, k] - 1
        pnl_gamma += np.exp(-r * t[k + 1]) * 0.5 * g * S[:, k] ** 2 * (sigma_couv**2 * dt - rend**2)
        cash = cash * np.exp(r * dt) + d * S[:, k + 1] * (np.exp(q * dt) - 1)   # intérêts + dividendes
        delta_prec = d
    payoff = np.maximum(S[:, -1] - K, 0) if option == "call" else np.maximum(K - S[:, -1], 0)
    c_fin = cout * np.abs(delta_prec) * S[:, -1]
    cash += delta_prec * S[:, -1] - c_fin - payoff                   # on solde la couverture et on paie le payoff
    couts += c_fin * np.exp(-r * T)
    return dict(pnl=cash * np.exp(-r * T), couts=couts, pnl_gamma=pnl_gamma)


# ----------------------------------------------------------------------------
#  3.4  Phoenix : prix et delta sur une grille (Black-Scholes), couverture
# ----------------------------------------------------------------------------

def _operateur_transition(x, mu, s, correction=True):
    """Matrice M telle que (M f)_i = E[f(x_i + mu + s Z)], f interpolée linéairement sur la grille x (pas h),
    prolongée par des constantes hors de la grille. Calcul exact pour l'interpolant : f = f_0 + sum_j c_j (y - x_j)^+
    et E[(Y - y)^+] = (m - y) N(d) + s phi(d), d = (m - y) / s.
    L'interpolation linéaire ajoute une variance h^2/6 par pas (variance de h U, U de densité triangulaire (1 - |u|)^+) :
    si correction, on la retire de s^2 (s doit rester > h/sqrt(6))."""
    h = x[1] - x[0]
    s_eff = np.sqrt(s**2 - h**2 / 6) if correction else s
    m = (x + mu)[:, None]
    d = (m - x[None, :]) / s_eff
    G = (m - x[None, :]) * norm.cdf(d) + s_eff * norm.pdf(d)
    n = len(x)
    D = np.zeros((n, n))                                 # c = D f (variations de pente de l'interpolant)
    i = np.arange(1, n - 1)
    D[i, i - 1], D[i, i], D[i, i + 1] = 1 / h, -2 / h, 1 / h
    D[0, 0], D[0, 1] = -1 / h, 1 / h
    D[n - 1, n - 2], D[n - 1, n - 1] = 1 / h, -1 / h
    M = G @ D
    M[:, 0] += 1.0
    M[np.abs(M) < 1e-14] = 0.0
    return M


@dataclass
class GrillePhoenix:
    """Prix du Phoenix (vivant) sur la grille t_k x (nombre m de coupons en mémoire) x ln(S/S0).
    V[k, m, j] = valeur des flux strictement postérieurs à t_k (à une date d'observation : flux de la date déjà payés)."""
    t: np.ndarray
    x: np.ndarray
    V: np.ndarray
    c: float
    obs_k: np.ndarray
    S0: float
    sigma: float
    memoire: bool = True                                  # False : une seule couche m = 0 (coupon manqué perdu)

    def valeur(self, k, S, m):
        """Valeur en t_k pour les spots S et les mémoires m (tableaux de même forme)."""
        out = np.empty(len(S))
        xs = np.log(S / self.S0)
        for mm in np.unique(m):
            sel = m == mm
            out[sel] = np.interp(xs[sel], self.x, self.V[k, mm])
        return out

    def delta(self, k, S, m):
        """Delta dV/dS en t_k (différences centrées sur la grille, puis interpolation)."""
        out = np.empty(len(S))
        xs = np.log(S / self.S0)
        for mm in np.unique(m):
            sel = m == mm
            dVdx = np.gradient(self.V[k, mm], self.x)
            out[sel] = np.interp(xs[sel], self.x, dVdx) / S[sel]
        return out


def _flux_date(Vpost, x, c, derniere, barriers):
    """Valeur juste avant une date d'observation, pour chaque mémoire m, à partir de la valeur juste après (Vpost).
    Renvoie un tableau (n_m, n_x) : flux de la date + valeur de continuation.
    Chaque indicatrice 1{p >= B} est remplacée par la part de la maille [x - h/2, x + h/2] située au-dessus de ln B :
    le saut est placé exactement à la barrière, et non au noeud le plus proche."""
    ac, cpn, prot = barriers
    h = x[1] - x[0]
    w = {B: np.clip((x + h / 2 - np.log(B)) / h, 0.0, 1.0) for B in barriers}
    p = np.exp(x)
    n_m = Vpost.shape[0]
    Vpre = np.empty_like(Vpost)
    for m in range(n_m):
        cpn_m = c * (1 + m)
        if derniere:
            Vpre[m] = w[prot] + (1 - w[prot]) * p + w[cpn] * cpn_m
        else:
            suite_ok = Vpost[0]                                   # coupon payé : mémoire remise à 0
            suite_ko = Vpost[min(m + 1, n_m - 1)]                 # coupon manqué : mémoire + 1
            Vpre[m] = w[ac] * (1.0 + cpn_m) + (w[cpn] - w[ac]) * (cpn_m + suite_ok) + (1 - w[cpn]) * suite_ko
    return Vpre


def _retropropagation(x, t, obs_k, M, r, c, barriers, garder, memoire=True):
    n_m = len(obs_k) if memoire else 1                    # sans mémoire : _flux_date avec une seule couche
    V = np.zeros((n_m, len(x)))
    tout = np.empty((len(t), n_m, len(x))) if garder else None
    if garder:
        tout[-1] = V
    obs = set(obs_k.tolist())
    for k in range(len(t) - 2, -1, -1):
        if k + 1 in obs:
            V = _flux_date(V, x, c, k + 1 == len(t) - 1, barriers)
        V = np.exp(-r * (t[k + 1] - t[k])) * (M @ V.T).T
        if garder:
            tout[k] = V
    return V, tout


def phoenix_grille(S0, r, q, sigma, n_par_an, c=None, obs_times=DATES_OBS, barriers=BARRIERES,
                   x_min=np.log(0.1), x_max=np.log(2.5), h=None, correction=True, memoire=True):
    """Prix du Phoenix sous Black-Scholes sur une grille (t, m, ln S/S0), avec un pas de temps 1/n_par_an
    (n_par_an multiple de 4 pour tomber sur les dates trimestrielles). Si c est None : coupon d'équilibre c* (par période),
    obtenu par linéarité (V = A + c B, deux rétropropagations). correction : retire la variance h^2/6 ajoutée par
    l'interpolation à chaque pas (False seulement pour le contrôle). Retourne une GrillePhoenix."""
    T = obs_times[-1]
    n = int(round(T * n_par_an))
    t = np.linspace(0, T, n + 1)
    obs_k = np.array([int(round(o * n_par_an)) for o in obs_times])
    assert np.allclose(t[obs_k], obs_times), "n_par_an doit faire tomber la grille sur les dates d'observation"
    dt = T / n
    s = sigma * np.sqrt(dt)
    if h is None:
        h = min(0.002, s / 4)
    x = np.arange(x_min, x_max + h / 2, h)
    M = _operateur_transition(x, (r - q - 0.5 * sigma**2) * dt, s, correction)
    j0 = np.argmin(np.abs(x))
    x = x - x[j0]                                         # un noeud exactement en S0
    if c is None:
        A, _ = _retropropagation(x, t, obs_k, M, r, 0.0, barriers, False, memoire)
        AB, _ = _retropropagation(x, t, obs_k, M, r, 1.0, barriers, False, memoire)
        c = (1 - A[0, j0]) / (AB[0, j0] - A[0, j0])
    _, V = _retropropagation(x, t, obs_k, M, r, c, barriers, True, memoire)
    return GrillePhoenix(t=t, x=x, V=V, c=c, obs_k=obs_k, S0=S0, sigma=sigma, memoire=memoire)


def couverture_phoenix(S, grille, r, q, cout=0.0, prime=1.0, barriers=BARRIERES):
    """La banque émet le Phoenix (elle encaisse `prime`, paie les flux au coupon grille.c) et se couvre avec le delta
    de `grille` à chaque date de grille.t. S : trajectoires (n_paths, n + 1) aux dates grille.t.
    Retourne dict(pnl, couts, flux) actualisés en 0 ; pnl = P&L final de la banque."""
    ac, cpn, prot = barriers
    t, S0 = grille.t, grille.S0
    n_paths, n = S.shape[0], len(t) - 1
    cash = np.full(n_paths, float(prime))
    delta_prec = np.zeros(n_paths)
    m = np.zeros(n_paths, dtype=int)
    vivant = np.ones(n_paths, dtype=bool)
    couts, flux = np.zeros(n_paths), np.zeros(n_paths)
    obs = {k: i for i, k in enumerate(grille.obs_k)}
    for k in range(n):
        d = np.zeros(n_paths)
        if vivant.any():
            d[vivant] = grille.delta(k, S[vivant, k], m[vivant])
        c_k = cout * np.abs(d - delta_prec) * S[:, k]
        cash -= (d - delta_prec) * S[:, k] + c_k
        couts += c_k * np.exp(-r * t[k])
        dt = t[k + 1] - t[k]
        cash = cash * np.exp(r * dt) + d * S[:, k + 1] * (np.exp(q * dt) - 1)
        delta_prec = d
        if k + 1 in obs:                                          # date d'observation : flux, mémoire, rappel
            p = S[:, k + 1] / S0
            derniere = k + 1 == n
            paie = vivant & (p >= cpn)
            f = np.where(paie, grille.c * (1 + m), 0.0)
            rappel = vivant & (p >= ac) & (not derniere)
            f += np.where(rappel, 1.0, 0.0)
            if derniere:
                f += np.where(vivant, np.where(p >= prot, 1.0, p), 0.0)
            if grille.memoire:
                m = np.where(paie, 0, np.where(vivant, m + 1, m))
            fin = rappel | (vivant & derniere)
            c_fin = cout * np.abs(delta_prec) * S[:, k + 1] * fin
            cash += np.where(fin, delta_prec * S[:, k + 1], 0.0) - c_fin - f   # on solde la couverture
            couts += c_fin * np.exp(-r * t[k + 1])
            flux += f * np.exp(-r * t[k + 1])
            delta_prec = np.where(fin, 0.0, delta_prec)
            vivant &= ~fin
    return dict(pnl=cash * np.exp(-r * t[-1]), couts=couts, flux=flux)


# ----------------------------------------------------------------------------
#  3.5 - 3.6  Monde Heston : trajectoires de couverture, coupon d'équilibre du Phoenix couvert
# ----------------------------------------------------------------------------

def chemins_heston_couverture(S0, r, q, params, n_par_an, n_paths, T=DATES_OBS[-1], seed=42):
    """Trajectoires de Heston (QE-M) aux dates de rééquilibrage t_k = k / n_par_an, S0 compris.
    Retourne (t, S), S de forme (n_paths, n + 1), directement utilisable par couverture_phoenix."""
    t = np.linspace(0, T, int(round(T * n_par_an)) + 1)
    S, _ = simulate_heston_paths(S0, r, q, *params, t[1:], n_paths, dt_max=1 / n_par_an, seed=seed)
    return t, np.hstack([np.full((n_paths, 1), float(S0)), S])


def cvar(x, alpha=0.01):
    """CVaR (expected shortfall) au niveau alpha d'un P&L : moyenne des alpha pires valeurs (nombre négatif = perte)."""
    x = np.sort(np.asarray(x))
    return x[:max(1, int(round(alpha * len(x))))].mean()


def var_pnl(x, alpha=0.01):
    """VaR au niveau alpha d'un P&L : quantile d'ordre alpha, plus grande des alpha pires valeurs (nombre négatif = perte)."""
    x = np.sort(np.asarray(x))
    return x[max(1, int(round(alpha * len(x)))) - 1]


def coupon_equilibre_couvert(S, sigma_couv, n_par_an, r, q, cout=0.0, c0=0.015, S0=S0_REF, n_iter=10, tol=1e-7,
                             obs_times=DATES_OBS, barriers=BARRIERES):
    """Coupon (par période) qui annule le P&L moyen du vendeur couvert en delta BS (vol sigma_couv), coûts compris.

    P&L(c) = 1 - (A + c B) + gains de couverture - coûts. À delta fixé, il est affine en c, de pente -B :
    point fixe c <- c + mean(P&L(c)) / mean(B), la grille (donc le delta) étant recalculée au coupon courant.
    Sous Q les gains de couverture sont d'espérance nulle : sans coûts on retrouve c* ; avec coûts, c* - E[C] / E[B].
    Retourne (c, res, B_moy) : res = couverture_phoenix au dernier coupon testé (écart < tol)."""
    c = c0
    for i in range(n_iter):
        g = phoenix_grille(S0, r, q, sigma_couv, n_par_an, c=c, obs_times=obs_times, barriers=barriers)
        res = couverture_phoenix(S, g, r, q, cout=cout, barriers=barriers)
        if i == 0:                                        # E[B] ne dépend pas de c : calculé une fois
            B_moy = phoenix_pv_components(S[:, g.obs_k], S0, obs_times, r, *barriers)[1].mean()
        dc = res["pnl"].mean() / B_moy
        c += dc
        if abs(dc) < tol:
            break
    return c, res, B_moy


# ############################################################################
#  PARTIE 4 — Deep Hedging : couverture apprise par un réseau de neurones
# ############################################################################
try:
    import torch
except ImportError:                                   # PyTorch ne sert qu'à la Partie 4
    torch = None


# ----------------------------------------------------------------------------
#  4.1 - 4.2  Données de couverture, P&L d'une stratégie quelconque (PyTorch)
# ----------------------------------------------------------------------------

@dataclass
class DonneesCouverture:
    """Tout ce qui ne dépend que des trajectoires, pas de la stratégie (tenseurs PyTorch, n trajectoires, N pas).
    S (n, N + 1) : spots aux dates t_k ; m (n, N) : coupons en mémoire en t_k ; base (n, N) : delta de référence
    en t_k (delta BS de la grille, ou 0) ; vivant (n, N) : 1 si le produit vit encore en t_k (flux de la date payés) ;
    A, B (n,) : valeur actuelle du capital et du nombre de coupons, flux actualisés = A + c B ; prime encaissée en 0 ;
    echelle : nombre d'actions par unité de nominal inverse (S0 pour le Phoenix de nominal 1, 1 pour un call sur une
    action) : le réseau voit et corrige les positions en nominal de sous-jacent, d'ordre 1."""
    S: object
    m: object
    base: object
    vivant: object
    A: object
    B: object
    c: float
    prime: float
    t: np.ndarray
    echelle: float = 1.0

    def __len__(self):
        return self.S.shape[0]

    def sous_ensemble(self, idx):
        return DonneesCouverture(self.S[idx], self.m[idx], self.base[idx], self.vivant[idx], self.A[idx], self.B[idx],
                                 self.c, self.prime, self.t, self.echelle)


def _tenseurs(dtype, *arrays):
    return [torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=dtype) for a in arrays]


def donnees_phoenix(S, grille, r, barriers=BARRIERES, prime=1.0, dtype=None):
    """Données de couverture du Phoenix au coupon grille.c, delta de référence = delta BS de la grille.
    Mémoire et état vivant suivent exactement couverture_phoenix (le flux d'une date est payé avant de rééquilibrer)."""
    dtype = dtype or torch.float32
    ac, cpn, prot = barriers
    n_paths, N = S.shape[0], len(grille.t) - 1
    obs = set(grille.obs_k.tolist())
    m, viv = np.zeros(n_paths, dtype=int), np.ones(n_paths, dtype=bool)
    M, V, D = np.zeros((n_paths, N)), np.zeros((n_paths, N)), np.zeros((n_paths, N))
    for k in range(N):
        if k in obs:                                      # date d'observation intermédiaire (k < N)
            p = S[:, k] / grille.S0
            paie, rappel = viv & (p >= cpn), viv & (p >= ac)
            if grille.memoire:
                m = np.where(paie, 0, np.where(viv, m + 1, m))
            viv = viv & ~rappel
        M[:, k], V[:, k] = m, viv
        if viv.any():
            D[viv, k] = grille.delta(k, S[viv, k], m[viv])
    A, B = phoenix_pv_components(S[:, grille.obs_k], grille.S0, grille.t[grille.obs_k], r, *barriers, memoire=grille.memoire)
    return DonneesCouverture(*_tenseurs(dtype, S, M, D, V, A, B), c=float(grille.c), prime=float(prime), t=grille.t,
                             echelle=float(grille.S0))


def donnees_call(S, t, K, r, q, sigma, base="zero", dtype=None):
    """Données de couverture d'un call vendu au prix BS (vol sigma). base = "zero" (réseau sans delta)
    ou "bs" (delta BS : la stratégie de référence de 3.2)."""
    dtype = dtype or torch.float32
    n_paths, N = S.shape[0], len(t) - 1
    D = bs_delta(S[:, :-1], K, t[-1] - t[:-1], r, q, sigma) if base == "bs" else np.zeros((n_paths, N))
    A = np.exp(-r * t[-1]) * np.maximum(S[:, -1] - K, 0.0)
    zeros = np.zeros((n_paths, N))
    return DonneesCouverture(*_tenseurs(dtype, S, zeros, D, np.ones((n_paths, N)), A, np.zeros(n_paths)),
                             c=0.0, prime=float(bs_price(S[0, 0], K, t[-1], r, q, sigma)), t=t)


def pnl_couverture(D, reseau=None, cout=0.0, r=R_REF, q=Q_REF, positions=False):
    """P&L actualisé de la banque (prime - flux + gains de couverture - coûts) pour la stratégie
    position_k = vivant_k x (base_k + correction du réseau / echelle). reseau = None : la stratégie de référence (base).
    Entrées du réseau : ln S multiplié par 4 et positions en nominal (x echelle), pour qu'elles soient d'ordre 1.
    Même comptabilité que couverture_phoenix / couverture_vanille ; différentiable en les poids du réseau.
    Retourne dict(pnl, couts[, positions]) : P&L et coûts actualisés en 0, positions (n, N) si demandées."""
    S = D.S
    n, N = S.shape[0], S.shape[1] - 1
    dt, T = D.t[1] - D.t[0], D.t[-1]
    capi, divi = math.exp(r * dt), math.exp(q * dt) - 1
    lnS = torch.log(S / S[:, :1])
    cash = torch.full((n,), D.prime, dtype=S.dtype)
    prec = torch.zeros(n, dtype=S.dtype)
    couts = torch.zeros(n, dtype=S.dtype)
    pos = []
    for k in range(N):
        d = D.base[:, k]
        if reseau is not None:
            e = D.echelle
            d = d + reseau.correction(D.t[k] / T, 4 * lnS[:, k], D.m[:, k], e * D.base[:, k], e * prec) / e
        d = d * D.vivant[:, k]                            # position nulle après un rappel
        ech = d - prec
        c_k = cout * ech.abs() * S[:, k]
        cash = cash - ech * S[:, k] - c_k
        couts = couts + c_k * math.exp(-r * D.t[k])
        cash = cash * capi + d * S[:, k + 1] * divi       # intérêts + dividendes
        prec = d
        if positions:
            pos.append(d)
    c_fin = cout * prec.abs() * S[:, -1]
    cash = cash + prec * S[:, -1] - c_fin                 # on solde la couverture à l'échéance
    couts = couts + c_fin * math.exp(-r * T)
    out = dict(pnl=cash * math.exp(-r * T) - (D.A + D.c * D.B), couts=couts)
    if positions:
        out["positions"] = torch.stack(pos, 1)
    return out


if torch is not None:
    class ReseauCouverture(torch.nn.Module):
        """Stratégie de couverture : un réseau partagé entre les dates (le temps est une entrée).
        Entrées en t_k : t_k / T, 4 ln(S_k / S0), m_k / 4, position précédente, et le delta BS si avec_delta
        (positions en nominal, cf. pnl_couverture).
        avec_delta = True : le réseau apprend une CORRECTION du delta. Sa dernière couche est nulle au départ :
        l'entraînement part exactement du delta BS (avec_delta = True) ou de l'absence de couverture (False)."""

        def __init__(self, avec_delta=True, n_caches=32, n_couches=2, seed=0):
            super().__init__()
            torch.manual_seed(seed)
            self.avec_delta = avec_delta
            couches, d = [], 5 if avec_delta else 4
            for _ in range(n_couches):
                couches += [torch.nn.Linear(d, n_caches), torch.nn.Tanh()]
                d = n_caches
            self.derniere = torch.nn.Linear(d, 1)
            torch.nn.init.zeros_(self.derniere.weight)
            torch.nn.init.zeros_(self.derniere.bias)
            self.net = torch.nn.Sequential(*couches, self.derniere)

        def correction(self, t, lnS, m, base, prec):
            cols = [torch.full_like(lnS, t), lnS, m / 4, prec] + ([base] if self.avec_delta else [])
            return self.net(torch.stack(cols, 1)).squeeze(1)


# ----------------------------------------------------------------------------
#  4.1 - 4.2  Critères de risque et entraînement
# ----------------------------------------------------------------------------

def perte_entrainement(X, critere, w=None, alpha=0.01):
    """Fonction de perte sur un mini-lot. "cvar" : Rockafellar-Uryasev, w + E[(-X - w)^+] / alpha (= -CVaR à l'optimum
    en w) ; "quad" : E[X^2], le risque total R_N^2 de 3.3."""
    if critere == "cvar":
        return w + torch.relu(-X - w).mean() / alpha
    return (X ** 2).mean()


def critere_empirique(X, critere, alpha=0.01):
    """Critère à minimiser, estimé sur un échantillon (validation, test) : -CVaR_alpha ou E[X^2]."""
    X = torch.as_tensor(X)
    if critere == "cvar":
        k = max(1, int(round(alpha * len(X))))
        return -torch.topk(X, k, largest=False).values.mean().item()
    return (X ** 2).mean().item()


def entrainer(reseau, D_app, D_val, critere="cvar", cout=0.0, r=R_REF, q=Q_REF, alpha=0.01, n_iter=1500,
              taille_lot=2**14, lr=1e-3, eval_tous=25, seed=0, verbose=True):
    """Adam sur des mini-lots tirés dans D_app, pas divisé par 3 à 60 % puis à 85 % des itérations ; le critère est
    suivi sur D_val et l'on garde les poids du meilleur point de validation (arrêt précoce).
    Retourne l'historique dict(it, lot, val, temps)."""
    gen = torch.Generator().manual_seed(seed)
    params = list(reseau.parameters())
    w = None
    if critere == "cvar":                                 # w initialisé à la VaR de la stratégie de départ
        with torch.no_grad():
            X0 = pnl_couverture(D_app, reseau, cout, r, q)["pnl"]
        w = torch.nn.Parameter(torch.quantile(-X0, 1 - alpha).detach())
        params.append(w)
    opt = torch.optim.Adam(params, lr=lr)
    pas = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.6 * n_iter), int(0.85 * n_iter)], gamma=1 / 3)
    hist = dict(it=[], lot=[], val=[], temps=0.0)
    meilleur, etat = np.inf, copy.deepcopy(reseau.state_dict())
    t0 = time.time()
    for it in range(n_iter + 1):
        if it % eval_tous == 0 or it == n_iter:
            with torch.no_grad():
                v = critere_empirique(pnl_couverture(D_val, reseau, cout, r, q)["pnl"], critere, alpha)
            hist["it"].append(it)
            hist["val"].append(v)
            if v < meilleur:
                meilleur, etat = v, copy.deepcopy(reseau.state_dict())
            if verbose and it % (10 * eval_tous) == 0:
                print(f"  it {it:5d} | validation {v:.5f} | {time.time() - t0:6.0f} s")
        if it == n_iter:
            break
        idx = torch.randint(len(D_app), (taille_lot,), generator=gen)
        X = pnl_couverture(D_app.sous_ensemble(idx), reseau, cout, r, q)["pnl"]
        loss = perte_entrainement(X, critere, w, alpha)
        opt.zero_grad()
        loss.backward()
        opt.step()
        pas.step()
        hist["lot"].append(loss.item())
    reseau.load_state_dict(etat)
    hist["temps"] = time.time() - t0
    return hist


def evaluer(X, alpha=0.01):
    """Indicateurs du P&L : moyenne, écart-type, CVaR_alpha, probabilité de perte (NumPy)."""
    X = np.asarray(X, dtype=float)
    return dict(moy=X.mean(), std=X.std(), cvar=cvar(X, alpha), p=(X < 0).mean())


def cvar_se(X, alpha=0.01, n_boot=200, seed=0):
    """Erreur standard de la CVaR empirique, par bootstrap."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    return np.std([cvar(X[rng.integers(0, len(X), len(X))], alpha) for _ in range(n_boot)])


# ############################################################################
#  PARTIE 5 — Structuration : un Phoenix pour chaque client (algorithme génétique)
# ############################################################################

MARGE_AN = 0.005                                  # marge de la banque : 0,5 % du nominal par année de maturité
SEUIL_CVAR = -0.05                                # règle de la banque : CVaR 1 % du P&L couvert (deep hedging) >= -5 %
TAUX_MIN = 0.90                                   # taux de versement minimal exigé par le client A, puis imposé par la banque
# Le filtre de l'étage 1 (CVaR sans couverture) n'est pas une constante : il est fixé dans le notebook par une
# régression de la CVaR couverte sur la CVaR sans couverture (10 structures couvertes par deep hedging, 5.2).

# ----------------------------------------------------------------------------
#  5.1  Espace des structures et marché
# ----------------------------------------------------------------------------

@dataclass
class Espace:
    """Valeurs permises de chaque gène (rappel B_ac, coupon B_c, protection B_p, maturité T, fréquence, mémoire).
    Un gène imposé par le client n'a qu'une valeur. Règle de construction : B_p <= B_c <= B_ac."""
    genes: dict

    def __post_init__(self):
        self.noms = tuple(self.genes)
        self.tailles = tuple(len(v) for v in self.genes.values())

    def structure(self, g):
        return {n: self.genes[n][i] for n, i in zip(self.noms, g)}

    def genome(self, **valeurs):
        """Indices d'une structure donnée par ses valeurs (ex. genome(B_ac=1.0, B_c=0.7, ...))."""
        return tuple(int(np.argmin([abs(float(v) - float(valeurs[n])) for v in self.genes[n]])) for n in self.noms)

    def _pct(self, n, i):
        return round(100 * self.genes[n][i])

    def valide(self, g):
        s = dict(zip(self.noms, g))
        return self._pct("B_p", s["B_p"]) <= self._pct("B_c", s["B_c"]) <= self._pct("B_ac", s["B_ac"])

    def reparer(self, g):
        """Rend une structure valide : baisse B_c sous B_ac (ou monte B_ac si B_c est imposée), puis baisse B_p sous B_c."""
        g = list(g)
        ia, ic, ip = (self.noms.index(n) for n in ("B_ac", "B_c", "B_p"))
        if self._pct("B_c", g[ic]) > self._pct("B_ac", g[ia]):
            ok = [i for i in range(self.tailles[ic]) if self._pct("B_c", i) <= self._pct("B_ac", g[ia])]
            if ok:
                g[ic] = max(ok)
            else:
                g[ia] = min(i for i in range(self.tailles[ia]) if self._pct("B_ac", i) >= self._pct("B_c", g[ic]))
        if self._pct("B_p", g[ip]) > self._pct("B_c", g[ic]):
            g[ip] = max(i for i in range(self.tailles[ip]) if self._pct("B_p", i) <= self._pct("B_c", g[ic]))
        return tuple(g)

    def tous(self):
        """Toutes les structures valides (espaces de taille raisonnable seulement)."""
        return [g for g in itertools.product(*(range(n) for n in self.tailles)) if self.valide(g)]

    def taille(self):
        """Nombre de structures valides, sans les énumérer."""
        ia, ic, ip = (self.genes[n] for n in ("B_ac", "B_c", "B_p"))
        triplets = sum(1 for a in ia for c in ic for p in ip if round(100 * p) <= round(100 * c) <= round(100 * a))
        return triplets * int(np.prod([len(self.genes[n]) for n in ("T", "freq", "memoire")]))

    def aleatoire(self, rng):
        """Structure valide tirée uniformément (rejet)."""
        while True:
            g = tuple(int(rng.integers(0, n)) for n in self.tailles)
            if self.valide(g):
                return g

    def libelle(self, g, court=False):
        return libelle_structure(self.structure(g), court)


def libelle_structure(s, court=False):
    txt = f"{100 * s['B_ac']:.0f} / {100 * s['B_c']:.0f} / {100 * s['B_p']:.0f}"
    if court:
        return txt + f", {s['T']} a, {s['freq']}/an" + (", M" if s["memoire"] else "")
    pluriel = "s" if s["T"] > 1 else ""
    return txt + f", {s['T']} an{pluriel}, {s['freq']} obs./an, " + ("avec" if s["memoire"] else "sans") + " mémoire"


def espace_structures(pas, B_ac=(0.90, 1.20), B_c=(0.50, 1.00), B_p=(0.40, 1.00), T=(1, 2, 3, 4, 5), freq=(1, 2, 4),
                      memoire=(True, False)):
    """Espace des structures, barrières de pas `pas` (0.05 : grille grossière, 0.01 : grille fine)."""
    plage = lambda a, b: tuple(float(v) for v in np.round(np.arange(a, b + pas / 2, pas), 2))
    return Espace({"B_ac": plage(*B_ac) if isinstance(B_ac, tuple) and len(B_ac) == 2 else B_ac,
                   "B_c": plage(*B_c) if isinstance(B_c, tuple) and len(B_c) == 2 else B_c,
                   "B_p": plage(*B_p) if isinstance(B_p, tuple) and len(B_p) == 2 else B_p,
                   "T": tuple(T), "freq": tuple(freq), "memoire": tuple(memoire)})


STANDARD = dict(B_ac=1.00, B_c=0.70, B_p=0.60, T=2, freq=4, memoire=True)    # Phoenix des Parties 0 à 4


@dataclass
class Marche:
    """Trajectoires communes à toutes les structures (nombres aléatoires communs), aux dates k / n_par_an."""
    S: np.ndarray
    n_par_an: int
    S0: float = S0_REF
    r: float = R_REF
    q: float = Q_REF


def simuler_marche(params, n_paths, seed, n_par_an=52, T_max=5.0, prime_risque=0.0, S0=S0_REF, r=R_REF, q=Q_REF):
    """Heston (QE-M) sur T_max années. prime_risque = 0 : sous Q ; > 0 : tendance r - q + prime (probabilité P,
    mêmes paramètres de variance). L'actualisation reste au taux r."""
    _, S = chemins_heston_couverture(S0, r + prime_risque, q, params, n_par_an, n_paths, T=T_max, seed=seed)
    return Marche(S=S, n_par_an=n_par_an, S0=S0, r=r, q=q)


# ----------------------------------------------------------------------------
#  5.2  Étage 1 : prix et risque sans couverture
# ----------------------------------------------------------------------------

def _dates(s, n_par_an):
    obs = np.arange(1, s["T"] * s["freq"] + 1) / s["freq"]
    return obs, np.rint(obs * n_par_an).astype(int)


def evaluer_prix(marche, s, c=None, marge_an=MARGE_AN, alpha=0.01):
    """Étage 1 (pricing seul). c = None : coupon par période fixé pour que le P&L moyen de la banque (sous la
    mesure du marché, sans couverture ni coûts) soit égal à la marge marge_an x T. Sinon, coupon imposé.
    Retourne le coupon annuel, la probabilité et la perte moyenne en capital du client, le taux de versement du
    coupon, la durée de vie moyenne et la CVaR du P&L de la banque non couverte."""
    m = marche
    obs, idx = _dates(s, m.n_par_an)
    p = m.S[:, idx] / m.S0
    A, B = phoenix_pv_components(m.S[:, idx], m.S0, obs, m.r, s["B_ac"], s["B_c"], s["B_p"], memoire=s["memoire"])
    marge = marge_an * s["T"]
    if c is None:
        c = (1.0 - marge - A.mean()) / B.mean()
    vivant = np.ones(len(p), dtype=bool)
    duree = np.full(len(p), obs[-1])
    n_vecues = n_versees = 0
    for i in range(len(obs)):
        n_vecues += vivant.sum()
        n_versees += (vivant & (p[:, i] >= s["B_c"])).sum()
        if i < len(obs) - 1:
            rappel = vivant & (p[:, i] >= s["B_ac"])
            duree[rappel] = obs[i]
            vivant &= ~rappel
    perte = np.where(vivant & (p[:, -1] < s["B_p"]), 1.0 - p[:, -1], 0.0)
    X0 = 1.0 - A - c * B                                   # P&L actualisé de la banque non couverte
    return dict(coupon=c * s["freq"], c=c, marge=marge, p_perte=(perte > 0).mean(), EL=perte.mean(),
                taux=n_versees / n_vecues, duree=duree.mean(), cvar0=cvar(X0, alpha), moy0=X0.mean(),
                EB=B.mean(), gain_client=(A + c * B - 1.0))


@dataclass
class Client:
    """Demande d'un client : espace (gènes qu'il impose), probabilité de perte maximale (sous Q, 1 : aucune limite),
    taux de versement minimal du coupon (0 : aucune exigence), filtre de la banque sur la CVaR sans couverture
    (None : aucun filtre)."""
    nom: str
    espace: Espace
    p_perte_max: float = 1.0
    taux_min: float = 0.0
    seuil_cvar0: float = None


def violation(ev, client):
    """Somme des violations relatives (sans unité) : P(perte) du client, taux de versement, CVaR sans couverture
    de la banque (filtre de l'étage 1). 0 = admissible. ev : une évaluation (dict de nombres) ou une table
    (dict de tableaux) : le résultat a alors une valeur par structure."""
    v = np.maximum(0.0, (ev["p_perte"] - client.p_perte_max) / client.p_perte_max)
    if client.seuil_cvar0 is not None:
        v = v + np.maximum(0.0, (client.seuil_cvar0 - ev["cvar0"]) / abs(client.seuil_cvar0))
    if client.taux_min > 0:
        v = v + np.maximum(0.0, (client.taux_min - ev["taux"]) / client.taux_min)
    return v


class Evaluateur:
    """g -> (coupon annuel, violation) pour un client, avec cache (une structure n'est évaluée qu'une fois)."""
    def __init__(self, marche, client):
        self.marche, self.client, self.cache = marche, client, {}

    def details(self, g):
        g = tuple(g)
        if g not in self.cache:
            ev = evaluer_prix(self.marche, self.client.espace.structure(g))
            ev.pop("gain_client")
            self.cache[g] = ev
        return self.cache[g]

    def __call__(self, g):
        ev = self.details(g)
        return ev["coupon"], float(violation(ev, self.client))


def table_exhaustive(evaluateur, fichier=None, recalculer=False):
    """Évalue toutes les structures valides de l'espace du client (ou recharge le fichier .npz déjà calculé) et
    remplit le cache de l'évaluateur. Retourne (genomes, dict colonne -> tableau)."""
    fichier = Path(fichier) if fichier else None
    if fichier is not None and fichier.exists() and not recalculer:
        d = np.load(fichier)
        genomes = [tuple(int(v) for v in g) for g in d["genomes"]]
        val = {k: d[k] for k in d.files if k != "genomes"}
        for i, g in enumerate(genomes):
            evaluateur.cache[g] = {k: val[k][i] for k in val}
        return genomes, val
    genomes = evaluateur.client.espace.tous()
    lignes = [evaluateur.details(g) for g in genomes]
    val = {k: np.array([l[k] for l in lignes]) for k in lignes[0]}
    if fichier is not None:
        fichier.parent.mkdir(parents=True, exist_ok=True)
        np.savez(fichier, genomes=np.array(genomes), **val)
    return genomes, val


def meilleures_distinctes(evaluateur, k, genomes=None):
    """Les k structures admissibles de plus gros coupon parmi `genomes` (défaut : toutes celles du cache), une seule
    par produit : deux structures de mêmes évaluations sur les mêmes trajectoires (ex. une seule observation, où le
    rappel et la mémoire ne jouent pas) sont le même produit pour le client et pour la banque."""
    genomes = list(evaluateur.cache) if genomes is None else genomes
    adm = [g for g in genomes if evaluateur(g)[1] <= 0]
    adm.sort(key=lambda g: -evaluateur.details(g)["coupon"])
    vus, out = set(), []
    for g in adm:
        e = evaluateur.details(g)
        cle = tuple(round(float(e[n]), 10) for n in ("coupon", "cvar0", "p_perte", "taux", "duree"))
        if cle not in vus:
            vus.add(cle)
            out.append(g)
        if len(out) == k:
            break
    return out


def cle_deb(objectif, viol):
    """Règles de Deb (2000) : admissible bat non admissible ; deux admissibles : meilleur objectif ;
    deux non admissibles : plus petite violation. Plus grande clé = meilleure structure."""
    return (1, objectif) if viol <= 0 else (0, -viol)


# ----------------------------------------------------------------------------
#  5.3  Recherches : algorithme génétique et recherche aléatoire
# ----------------------------------------------------------------------------

@dataclass
class ResultatRecherche:
    meilleur: tuple               # meilleure structure trouvée (règles de Deb)
    courbe: list                  # meilleure clé de Deb après chaque nouvelle évaluation
    generations: list = field(default_factory=list)   # AG : populations successives

    @property
    def n_eval(self):
        return len(self.courbe)


class _CompteurRecherche:
    """Compte les structures distinctes évaluées par UNE recherche et garde la meilleure clé courante."""
    def __init__(self, evaluer):
        self.evaluer, self.cache, self.courbe, self.meilleur = evaluer, {}, [], None

    def cle(self, g):
        g = tuple(g)
        if g not in self.cache:
            self.cache[g] = cle_deb(*self.evaluer(g))
            if self.meilleur is None or self.cache[g] > self.cache[self.meilleur]:
                self.meilleur = g
            self.courbe.append(self.cache[self.meilleur])
        return self.cache[g]


def muter(g, espace, rng, p_mut):
    """Chaque gène, avec probabilité p_mut, saute de 1 à k crans (k = 10 % du nombre de valeurs, au moins 1),
    vers le haut ou vers le bas, sans sortir de la liste."""
    g = list(g)
    for i, n in enumerate(espace.tailles):
        if n > 1 and rng.random() < p_mut:
            k = max(1, n // 10)
            pas = int(rng.integers(1, k + 1)) * int(rng.choice((-1, 1)))
            g[i] = int(np.clip(g[i] + pas, 0, n - 1))
    return tuple(g)


def algo_genetique(espace, evaluer, n_pop=40, n_gen=40, p_mut=1 / 6, n_elite=2, seed=0):
    """Tournoi à deux (règles de Deb), croisement uniforme, mutation, réparation, élitisme.
    evaluer : g -> (objectif, violation)."""
    rng = np.random.default_rng(seed)
    ev = _CompteurRecherche(evaluer)
    pop = [espace.aleatoire(rng) for _ in range(n_pop)]
    generations = []
    for gen in range(n_gen + 1):
        cles = [ev.cle(g) for g in pop]
        generations.append(list(pop))
        if gen == n_gen:
            break
        ordre = sorted(range(n_pop), key=lambda i: cles[i], reverse=True)
        nouvelle = [pop[i] for i in ordre[:n_elite]]                       # élitisme
        while len(nouvelle) < n_pop:
            parents = []
            for _ in range(2):                                             # tournoi à deux
                i, j = rng.integers(0, n_pop, 2)
                parents.append(pop[i] if cles[i] >= cles[j] else pop[j])
            enfant = tuple(a if rng.random() < 0.5 else b for a, b in zip(*parents))   # croisement uniforme
            nouvelle.append(espace.reparer(muter(enfant, espace, rng, p_mut)))
        pop = nouvelle
    return ResultatRecherche(meilleur=ev.meilleur, courbe=ev.courbe, generations=generations)


def recherche_aleatoire(espace, evaluer, budget, seed=0):
    """Tire `budget` structures valides distinctes au hasard."""
    rng = np.random.default_rng(seed)
    ev = _CompteurRecherche(evaluer)
    while len(ev.courbe) < budget:
        ev.cle(espace.aleatoire(rng))
    return ResultatRecherche(meilleur=ev.meilleur, courbe=ev.courbe)


# ----------------------------------------------------------------------------
#  5.2 (suite)  Étage 2 : la banque couvre les meilleures structures par deep hedging
# ----------------------------------------------------------------------------

def vol_couverture(s, params=HESTON_REF, S0=S0_REF, r=R_REF, q=Q_REF):
    """Vol implicite de Heston au strike de la protection et à la maturité du produit (choix de sigma_60 en 3.5)."""
    K = s["B_p"] * S0
    return implied_vol(float(np.squeeze(heston_call(S0, K, s["T"], r, q, *params))), S0, K, s["T"], r, q)


def donnees_structure(marche, s, c, sigma, dtype=None):
    """Données de couverture (Partie 4) d'une structure quelconque au coupon c (par période) :
    delta de référence = delta BS de la grille à la vol sigma. Retourne (données, grille)."""
    obs, idx = _dates(s, marche.n_par_an)
    bar = (s["B_ac"], s["B_c"], s["B_p"])
    # h = 0,004 (au lieu de 0,002) : grille deux fois plus légère pour des maturités jusqu'à 5 ans ; sur le Phoenix
    # standard, le coupon d'équilibre de la grille ne change que de 5e-6 % par an.
    grille = phoenix_grille(marche.S0, marche.r, marche.q, sigma, marche.n_par_an, c=c, obs_times=obs, barriers=bar,
                            h=0.004, memoire=s["memoire"])
    return donnees_phoenix(marche.S[:, :idx[-1] + 1], grille, marche.r, barriers=bar, dtype=dtype), grille


def coupon_couvert(X, B, c, marge):
    """Stratégie fixée : X(c') = X(c) - (c' - c) B (4.6). Coupon c' (par période) qui ramène le P&L moyen à la marge,
    et P&L à ce coupon."""
    c2 = c + (X.mean() - marge) / B.mean()
    return c2, X - (c2 - c) * B


def couvrir_deep_hedging(s, c, marge, m_app, m_test, n_val, sigma=None, cout=0.001, n_iter=300, taille_lot=2**13,
                         etat_init=None, fichier=None, reentrainer=False, seed=0):
    """Étage 2 : la banque vend la structure s au coupon c (par période, étage 1) et la couvre avec un réseau CVaR
    (Partie 4), entraîné sur m_app (les n_val dernières trajectoires servent à la validation) en partant des poids
    etat_init (réseau de la Partie 4), ou rechargé depuis `fichier`. Sur m_test, on compare le réseau, le delta BS et
    l'absence de couverture ; pour chacune, le coupon est recalculé à stratégie fixée pour que le P&L moyen soit égal
    à la marge (coûts de couverture compris). Retourne un dict (réseau, coupons par période, P&L au coupon, B)."""
    sigma = vol_couverture(s) if sigma is None else sigma
    reseau = ReseauCouverture(seed=seed)
    fichier = Path(fichier) if fichier else None
    sauve = torch.load(fichier, weights_only=False) if fichier is not None and fichier.exists() and not reentrainer else None
    if sauve is not None and (sauve.get("s") != s or abs(sauve.get("c", np.nan) - c) > 1e-12):
        print(f"{fichier.name} : réseau sauvé pour une autre structure ou un autre coupon, réentraînement")
        sauve = None
    if sauve is not None:
        reseau.load_state_dict(sauve["etat"])
        hist = sauve["hist"]
    else:
        D, _ = donnees_structure(m_app, s, c, sigma)
        n = len(D)
        if etat_init is not None:
            reseau.load_state_dict(etat_init)
        hist = entrainer(reseau, D.sous_ensemble(slice(0, n - n_val)), D.sous_ensemble(slice(n - n_val, n)), "cvar",
                         cout=cout, n_iter=n_iter, taille_lot=taille_lot, seed=seed, verbose=False)
        if fichier is not None:
            fichier.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(etat=reseau.state_dict(), hist=hist, s=dict(s), c=float(c)), fichier)
    Dt, _ = donnees_structure(m_test, s, c, sigma)
    B = Dt.B.numpy()
    with torch.no_grad():
        X = {"deep hedging": pnl_couverture(Dt, reseau, cout)["pnl"].numpy(),
             "delta BS": pnl_couverture(Dt, None, cout)["pnl"].numpy()}
    X["sans couverture"] = (Dt.prime - (Dt.A + Dt.c * Dt.B)).numpy()
    out = dict(reseau=reseau, hist=hist, sigma=sigma, B=B, c={}, X={})
    for k, x in X.items():
        out["c"][k], out["X"][k] = coupon_couvert(x, B, c, marge)
    return out



def couvrir_structure(nom, s, graine, marche, etat_init, dossier, params=HESTON_REF, cout=0.001, recalculer=False):
    """Étage 2 d'une structure s : réseau CVaR réentraîné (départ : poids etat_init de la Partie 4, réseau sauvé dans
    dossier/dh_{nom}.pt), comparé au delta et à l'absence de couverture sur des trajectoires de test neuves ; coupons
    recalculés pour que le P&L moyen soit égal à la marge. Les critères du client sont recalculés sur ces mêmes
    trajectoires neuves. marche : trajectoires de l'étage 1 (coupon brut)."""
    e1 = evaluer_prix(marche, s)
    m_app = simuler_marche(params, 80_000, seed=graine, T_max=s["T"])
    m_test = simuler_marche(params, 50_000, seed=graine + 1, T_max=s["T"])
    res = couvrir_deep_hedging(s, e1["c"], e1["marge"], m_app, m_test, 20_000, cout=cout, etat_init=etat_init,
                               fichier=Path(dossier) / f"dh_{nom}.pt", reentrainer=recalculer)
    res.update(s=s, e1=e1, cvar_dh=cvar(res["X"]["deep hedging"]), coupon_dh=res["c"]["deep hedging"] * s["freq"])
    res["test"] = evaluer_prix(m_test, s, c=res["c"]["deep hedging"])
    return res


def accepte(res, client):
    """Règle de la banque (CVaR couverte) et contraintes du client, toutes sur les trajectoires de test."""
    t = res["test"]
    return res["cvar_dh"] >= SEUIL_CVAR and t["p_perte"] <= client.p_perte_max and t["taux"] >= client.taux_min


def etage2(prefixe, cands, client, graine, couvrir, n_cand=5):
    """Couvre les candidats dans l'ordre de l'étage 1 : les n_cand premiers, puis un par un tant qu'aucun n'est accepté.
    couvrir : (nom, s, graine) -> résultat de couvrir_structure. Retenu : le plus gros coupon net parmi les acceptés."""
    out = []
    for j, s in enumerate(cands):
        if j >= n_cand and any(x["ok"] for x in out):
            break
        res = couvrir(f"{prefixe}_{j}", s, graine + 10 * j)
        res["ok"] = accepte(res, client)
        out.append(res)
    if not any(x["ok"] for x in out):
        raise RuntimeError("aucun candidat ne passe l'étage 2")
    return out, max((x for x in out if x["ok"]), key=lambda x: x["coupon_dh"])


# Couleurs des trois stratégies dans les figures de la Partie 5
COULEURS_STRAT = {"sans couverture": "#8a8984", "delta BS": PALETTE[5], "deep hedging": PALETTE[2]}


def legende(ax, **kw):
    """Légende à marqueurs de taille uniforme : les nuages ont des points minuscules, les repères (standard...) de gros marqueurs."""
    lg = ax.legend(frameon=False, fontsize=8, **kw)
    for h in getattr(lg, "legend_handles", getattr(lg, "legendHandles", [])):
        if hasattr(h, "get_sizes") and len(h.get_sizes()):
            h.set_sizes([float(np.clip(h.get_sizes()[0], 30, 100))])
    return lg


def figure_etage2(liste, retenu, client, couleur, titre):
    """Étage 2 d'un client : risque de la banque, coupon, puis critères du client sur les trajectoires de test."""
    pct = lambda x: 100 * np.asarray(x)
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    axs = axs.ravel()
    x_, w = np.arange(len(liste)), 0.38
    lab = [libelle_structure(x["s"], court=True).replace(", ", "\n", 1) for x in liste]
    for j, k in enumerate(["sans couverture", "deep hedging"]):
        v = [-pct(cvar(x["X"][k])) for x in liste]
        e = [2 * pct(cvar_se(x["X"][k], n_boot=100)) for x in liste]
        axs[0].bar(x_ + (j - 0.5) * w, v, w, yerr=e, capsize=3, color=COULEURS_STRAT[k], label=k)
    axs[0].axhline(-pct(SEUIL_CVAR), c="#2c2c2a", ls="--", lw=1.2, label="règle de la banque (5 %)")
    axs[0].set_ylabel("|CVaR 1 %| de la banque (% du nominal, ± 2 se)"); axs[0].set_title("Risque de queue de la banque")
    for j, (l_, f) in enumerate([("coupon brut (étage 1)", lambda x: x["e1"]["coupon"]),
                                 ("coupon net (deep hedging, coûts compris)", lambda x: x["coupon_dh"])]):
        axs[1].bar(x_ + (j - 0.5) * w, [pct(f(x)) for x in liste], w, color=couleur, alpha=0.45 + 0.55 * j, label=l_)
    axs[1].set_ylabel("coupon annuel (% par an)"); axs[1].set_title("Coupon brut et coupon net")
    axs[2].bar(x_, [pct(x["test"]["taux"]) for x in liste], 0.6, color=couleur)
    axs[2].axhline(pct(client.taux_min), c="#2c2c2a", ls="--", lw=1.2, label="exigence")
    axs[2].set_ylim(pct(client.taux_min) - 10, 100); axs[2].set_title("Taux de versement (%)")
    axs[3].bar(x_, [pct(x["test"]["p_perte"]) for x in liste], 0.6, color=couleur)
    if client.p_perte_max < 1:
        axs[3].axhline(pct(client.p_perte_max), c="#2c2c2a", ls="--", lw=1.2, label="limite")
    axs[3].set_title("Probabilité de perte du client (%)")
    for ax in axs:
        ax.set_xticks(x_); ax.set_xticklabels(lab, fontsize=7)
        for i, x in enumerate(liste):
            if x is retenu:
                ax.get_xticklabels()[i].set_fontweight("bold")
            if not x["ok"]:
                ax.get_xticklabels()[i].set_color("#a8a7a2")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
        style_axes(ax)
    fig.suptitle(f"{titre} — retenu (en gras) : {libelle_structure(retenu['s'])}\nen gris : refusés (trajectoires de test)")
    fig.tight_layout()
    return fig
