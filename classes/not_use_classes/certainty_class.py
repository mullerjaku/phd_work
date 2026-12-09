import numpy as np
from classes.json_class import GoalManager

class CertaintyEvaluator:
    def __init__(self, dim_size,
                cw=0.5, ca=0.7, cp=2.0, M=3.0, Nsp=3, K=0.05):
        self.bounds = np.array([[0.0, 1.0]] * dim_size)
        self.cw = cw
        self.ca = ca
        self.cp = cp
        self.M = M
        self.Nsp = Nsp
        self.K = K

    def compute_h_lim(self, trace_array, dim):
        if len(trace_array) == 0:
            return (self.bounds[dim, 1] - self.bounds[dim, 0]) / 2
        sorted_vals = np.sort(np.array(trace_array)[:, dim])
        diffs = np.diff(sorted_vals)
        Dm = np.max(diffs) if len(diffs) > 0 else 0.01
        Lsup = self.bounds[dim, 1]
        Linf = self.bounds[dim, 0]
        Drm = max(Lsup - sorted_vals.max(), sorted_vals.min() - Linf)
        NT = len(trace_array)
        hlim = (Dm + (Drm - Dm) * self.K * (NT - 1)) / 2 if Drm > Dm else Dm / 2
        return hlim

    def effective_distance(self, h, hlim):
        if abs(h) < hlim:
            return abs(h)
        else:
            return hlim + (abs(h) - hlim) * self.M

    def compute_trace_weight(self, p, trace_point, hlims):
        hjm = p - trace_point
        L = self.bounds[:, 1] - self.bounds[:, 0]  # dimension ranges
        hnjm = [self.effective_distance(hjm[m], hlims[m]) / L[m] for m in range(len(hjm))]
        dcert = np.linalg.norm(hnjm)
        hjm_norm = hjm / L
        dj = np.linalg.norm(hjm_norm)
        return max(0, 1 - dcert) / (dj + 1/self.Nsp)

    def calculate_certainty(self, state, p_traces = [], n_traces = [], w_traces=[]):
        state = np.array(state)
        if len(p_traces) + len(w_traces) == 0:
            return 0.0

        hlims = [self.compute_h_lim(p_traces, dim) for dim in range(len(state))]

        def total_weight(traces, sign=1.0):
            return sum(self.compute_trace_weight(state, t, hlims) for t in traces) * sign

        A = self.cp * (
            total_weight(p_traces)
            + self.cw * total_weight(w_traces)
            - self.ca * total_weight(n_traces)
        )

        return np.sign(A) * np.abs(np.tanh(A)) ** 0.1
    
    def get_traces_for_goal(self, goal, filename="/home/citic_gii/my_intrinsic_motivation/data/Traces.json"):
        import json
        with open(filename, 'r') as f:
            data = json.load(f)

        if not data:
            return {"p_traces": [], "w_traces": [], "n_traces": []}
        
        p_traces = []
        w_traces = []
        n_traces = []
        for entry in data:
            if np.array_equal(entry.get("goal"), goal):
                p_traces.extend(entry.get("p_trace", []))
                w_traces.extend(entry.get("w_trace", []))
                n_traces.extend(entry.get("n_trace", []))

        return {"p_traces": p_traces, "w_traces": w_traces, "n_traces": n_traces}
    


    