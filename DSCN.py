# -*- coding: utf-8 -*-
import numpy as np
import numpy.matlib
from math import sqrt

import scipy
from scipy.special import expit
from sklearn import metrics


class DSCN(object):
    """
    Deep Stochastic Configuration Networks (DeepSCN / DSCN)
    - Cascaded inputs: each layer takes output of previous layer as input
    - Direct links from ALL hidden nodes (across all layers) to output
    - Hidden parameters (W,b) are stochastically configured under supervisory inequality
    - Read-out weights Beta are computed by least squares on joint hidden matrix H_all
    """

    name = "Deep Stochastic Configuration Networks"
    version = "1.0 (python re-implementation)"

    # ---------- ctor ----------
    def __init__(self,
                 M=4,                      # max hidden layers
                 L_max=50,                 # max hidden nodes per layer (int or list)
                 T_max=100,                # max random trials per (lambda, r)
                 tol=1e-4,                 # tolerance on RMSE
                 Lambdas=(0.5, 1, 3, 5, 7, 9, 15, 25, 50, 100),
                 r=(0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999),
                 nB=1,
                 verbose=50):

        self.M = int(M)
        self.T_max = int(T_max)
        self.tol = float(tol)
        self.Lambdas = np.array(list(Lambdas), dtype=float)
        self.r = np.array(list(r), dtype=float)
        self.nB = int(nB)

        # IMPORTANT: avoid modulo by zero
        self.verbose = int(verbose) if int(verbose) > 0 else 1

        # L_max can be scalar or list per layer
        if isinstance(L_max, (list, tuple, np.ndarray)):
            Lm = list(L_max)
            if len(Lm) < self.M:
                # pad with last value
                Lm = Lm + [Lm[-1]] * (self.M - len(Lm))
            self.L_max = [int(v) for v in Lm[:self.M]]
        else:
            self.L_max = [int(L_max) for _ in range(self.M)]

        # ---------- learned parameters / state ----------
        self.layers = []            # list of dicts: {"W":..., "b":..., "H":...}
        self.H_all = None           # joint hidden output matrix (N x L_total)
        self.Beta = None            # (L_total x m)
        self.L_total = 0            # total hidden nodes across layers
        self.COST = None            # RMSE at end

    # ---------- utilities ----------
    def printProperties(self):
        print(f"   Name: {self.name}")
        print(f"version: {self.version}")
        print(f" layers: {len(self.layers)} / M={self.M}")
        print(f"L_total: {self.L_total}")
        if self.H_all is None:
            print("  H_all: None")
        else:
            print(f"  H_all: {self.H_all.shape}")
        if self.Beta is None:
            print("  Beta : None")
        else:
            print(f"  Beta : {self.Beta.shape}")
        print(f"     r : {self.r}")
        print(f"   tol : {self.tol}")
        print(f"Lambdas: {self.Lambdas}")
        print(f" L_max : {self.L_max}")
        print(f" T_max : {self.T_max}")
        print(f"    nB : {self.nB}")
        print(f"verbose: {self.verbose}")
        print(f"  COST : {self.COST}")

    def RMSE(self, E):
        # E: N x m
        EN = E.shape[0]
        return sqrt(np.sum(np.sum(E**2, axis=0) / EN, axis=0))

    # supervisory inequality (same as SCN)
    def inequalityEq(self, eq, gk, r_L):
        # eq, gk are column vectors (N x 1)
        ksi = ((eq.conj().T @ gk) ** 2) / (gk.conj().T @ gk) - (1 - r_L) * (eq.conj().T @ eq)
        return ksi

    # ---------- layer management ----------
    def _ensure_layer(self, layer_idx, N):
        while len(self.layers) <= layer_idx:
            self.layers.append({"W": None, "b": None, "H": np.zeros((N, 0))})

    def _layer_activation(self, X_in, W, b):
        # sigmoid hidden units
        return expit(X_in @ W + b)

    def _get_layer_output(self, layer_idx, X_in):
        """
        Compute output of layer layer_idx given input X_in using stored W,b.
        (We also store H when nodes are added, so usually no need to recompute.)
        """
        layer = self.layers[layer_idx]
        if layer["W"] is None or layer["b"] is None or layer["H"].shape[1] == 0:
            return np.zeros((X_in.shape[0], 0))
        return self._layer_activation(X_in, layer["W"], layer["b"])

    # ---------- joint least squares ----------
    def computeBeta(self, H_all, T):
        self.Beta = np.linalg.pinv(H_all) @ T

    def getOutput(self, X):
        """
        For DeepSCN, the forward pass depends on the cascaded hidden layers.
        Here we rebuild all layer outputs sequentially and then compute output via Beta on joint H_all.
        NOTE: during training we keep H_all updated incrementally, so for inference we rebuild.
        """
        if self.Beta is None or self.L_total == 0:
            raise RuntimeError("Model is not trained yet (no Beta).")

        X_in = X
        H_blocks = []
        for li, layer in enumerate(self.layers):
            if layer["W"] is None or layer["b"] is None:
                break
            H_li = self._layer_activation(X_in, layer["W"], layer["b"])  # N x L_li
            H_blocks.append(H_li)
            X_in = H_li  # cascaded inputs
        H_all = np.concatenate(H_blocks, axis=1) if len(H_blocks) else np.zeros((X.shape[0], 0))
        return H_all @ self.Beta

    # ---------- label / accuracy ----------
    def getLabel(self, X):
        O = self.getOutput(X)  # N x m
        N, p = O.shape
        ON = np.zeros((N, p), dtype=float)
        ind = np.argmax(O, axis=1)
        if p > 1:
            ON[np.arange(N), ind] = 1.0
        else:
            ON[:, 0] = (O[:, 0] > 0.5).astype(float)
        return ON

    def getAccuracy(self, X, T):
        O = self.getLabel(X)
        cm = metrics.confusion_matrix(T.argmax(axis=1), O.argmax(axis=1))
        return (O, cm)

    # ---------- node search (per layer) ----------
    def sc_Search(self, X_in, E0):
        """
        Search for a good node (w,b) for current layer input X_in using current residual E0 (N x m).
        Returns: (w_best, b_best, Flag)
        """
        Flag = 0
        WB = []
        bB = []
        C = []

        d = X_in.shape[1]
        m = E0.shape[1]

        nC = 0
        for Lambda in self.Lambdas:
            WT = Lambda * (2 * np.random.rand(d, self.T_max) - 1)
            bT = Lambda * (2 * np.random.rand(1, self.T_max) - 1)
            HT = expit(X_in @ WT + bT)

            for r_L in self.r:
                for t in range(self.T_max):
                    H_t = HT[:, t]  # (N,)
                    ksi_m = np.zeros((1, m), dtype=np.float64)

                    gk = H_t.reshape(-1, 1)
                    denom_ok = float(gk.conj().T @ gk) > 0.0
                    if not denom_ok:
                        continue

                    for i_m in range(m):
                        eq = E0[:, i_m].reshape(-1, 1)
                        ksi_m[0, i_m] = self.inequalityEq(eq, gk, r_L)

                    Ksi_t = np.sum(ksi_m, axis=1).reshape(1, 1)

                    if np.min(ksi_m) > 0:
                        if isinstance(C, list):
                            C = Ksi_t
                            WB = WT[:, t].reshape(-1, 1)
                            bB = bT[:, t].reshape(-1, 1)
                        else:
                            C = np.concatenate([C, Ksi_t], axis=1)
                            WB = np.concatenate([WB, WT[:, t].reshape(-1, 1)], axis=1)
                            bB = np.concatenate([bB, bT[:, t].reshape(-1, 1)], axis=1)

                nC = 0 if isinstance(C, list) else C.shape[1]
                if nC >= self.nB:
                    break
            if nC >= self.nB:
                break

        if nC >= self.nB:
            I = C.argsort(axis=1)[:, ::-1]
            I_nb = I[0, 0:self.nB]
            WB = WB[:, I_nb]
            bB = bB[:, I_nb]
        else:
            Flag = 1

        return WB, bB, Flag

    # ---------- add node to a layer + update joint H_all ----------
    def addNode(self, layer_idx, X_in, w_L, b_L):
        """
        Add one node to layer layer_idx, update stored W,b,H for this layer,
        and append this node output to joint H_all.
        """
        N = X_in.shape[0]
        self._ensure_layer(layer_idx, N)

        layer = self.layers[layer_idx]

        # append parameters
        if layer["W"] is None:
            layer["W"] = w_L
        else:
            layer["W"] = np.concatenate([layer["W"], w_L], axis=1)

        if layer["b"] is None:
            layer["b"] = b_L
        else:
            layer["b"] = np.concatenate([layer["b"], b_L], axis=1)

        # compute new node output and append to layer H
        h_new = expit(X_in @ w_L + b_L)  # N x 1
        layer["H"] = np.concatenate([layer["H"], h_new], axis=1)

        # append to global H_all
        if self.H_all is None:
            self.H_all = h_new.copy()
        else:
            self.H_all = np.concatenate([self.H_all, h_new], axis=1)

        self.L_total += 1

    # ---------- update Beta / residual ----------
    def upgradeDSCN(self, T):
        """
        Uses current H_all to compute Beta, output O, residual E, and RMSE Error.
        """
        self.computeBeta(self.H_all, T)
        O = self.H_all @ self.Beta
        E = T - O
        Error = self.RMSE(E)
        self.COST = Error
        return O, E, Error

    # ---------- training: regression ----------
    def regression(self, X, T):
        """
        Train DeepSCN for regression.
        """
        N = X.shape[0]
        self.layers = []
        self.H_all = None
        self.Beta = None
        self.L_total = 0

        E = T.copy()
        Error = self.RMSE(E)
        ErrorList = []

        X_in = X
        for n in range(self.M):
            if Error <= self.tol:
                break

            # reset per-layer input is current X_in (cascaded from previous layer)
            for L_n in range(self.L_max[n]):
                if Error <= self.tol:
                    break

                if (self.L_total % self.verbose) == 0:
                    print(f"[Layer {n+1}/{self.M}] #L_total:{self.L_total}\tRMSE:{Error:.4f}")

                w_L, b_L, Flag = self.sc_Search(X_in, E)
                if Flag == 1:
                    break

                # add nodes one-by-one (nB typically 1)
                for j in range(w_L.shape[1]):
                    self.addNode(n, X_in, w_L[:, j:j+1], b_L[:, j:j+1])
                    _, E, Error = self.upgradeDSCN(T)

                    if isinstance(ErrorList, list):
                        ErrorList = np.array(Error, dtype=np.float64).reshape(1, 1)
                    else:
                        ErrorList = np.concatenate(
                            [np.array(ErrorList, dtype=np.float64),
                             np.array(Error, dtype=np.float64).reshape(1, 1)],
                            axis=1
                        )

                    if Error <= self.tol or self.L_total >= sum(self.L_max):
                        break

            # after finishing this layer, set input for next layer = output of this layer
            self._ensure_layer(n, N)
            X_in = self.layers[n]["H"]

        print("End Searching ...")
        print(f"#L_total:{self.L_total}\tRMSE:{Error:.4f}")
        print("***************************************")
        self.printProperties()
        return ErrorList

    # ---------- training: classification ----------
    def classification(self, X, T):
        """
        Train DeepSCN for classification (T is one-hot N x m).
        Returns ErrorList, RateList (training).
        """
        N = X.shape[0]
        self.layers = []
        self.H_all = None
        self.Beta = None
        self.L_total = 0

        E = T.copy()
        Error = self.RMSE(E)
        ErrorList = []
        RateList = []
        rate = 0.0

        X_in = X
        for n in range(self.M):
            if Error <= self.tol:
                break

            for L_n in range(self.L_max[n]):
                if Error <= self.tol:
                    break

                if (self.L_total % self.verbose) == 0:
                    print(f"[Layer {n+1}/{self.M}] #L_total:{self.L_total}\tRMSE:{Error:.4f}\tACC:{rate:.4f}")

                w_L, b_L, Flag = self.sc_Search(X_in, E)
                if Flag == 1:
                    break

                for j in range(w_L.shape[1]):
                    self.addNode(n, X_in, w_L[:, j:j+1], b_L[:, j:j+1])

                    _, E, Error = self.upgradeDSCN(T)

                    O = self.getLabel(X)
                    rate = metrics.accuracy_score(T, O)

                    if isinstance(ErrorList, list):
                        ErrorList = np.array(Error, dtype=np.float64).reshape(1, 1)
                    else:
                        ErrorList = np.concatenate(
                            [np.array(ErrorList, dtype=np.float64),
                             np.array(Error, dtype=np.float64).reshape(1, 1)],
                            axis=1
                        )

                    if isinstance(RateList, list):
                        RateList = np.array(rate, dtype=np.float64).reshape(1, 1)
                    else:
                        RateList = np.concatenate(
                            [np.array(RateList, dtype=np.float64),
                             np.array(rate, dtype=np.float64).reshape(1, 1)],
                            axis=1
                        )

                    if Error <= self.tol or self.L_total >= sum(self.L_max):
                        break

            self._ensure_layer(n, N)
            X_in = self.layers[n]["H"]

        print("End Searching ...")
        print(f"#L_total:{self.L_total}\tRMSE:{Error:.4f}\tACC:{rate:.4f}")
        print("***************************************")
        self.printProperties()
        return ErrorList, RateList
