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
        L = self.bounds[:, 1] - self.bounds[:, 0]  # rozsahy dimenzí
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
    

# json_manager = GoalManager("/home/citic_gii/my_intrinsic_motivation/data/Data.json")
# selected_goal = [0.171651700163, 0.005259250315010401, 0.29360574386581373, 0.002886796630634839, 0.41779397487933095, 1.0, 0.0, 1.0] 
# perception_for_goal_, paths_for_goal_, competence_for_goal_, delta_competences_for_goal_ = json_manager.collect_similar_goals(selected_goal)
# lengths = [len(path) for path in perception_for_goal_]
# min_index = np.argmin(lengths)
# min_index = 0 #Pro test nastavuji na 1
# shortest_path = np.array(perception_for_goal_[min_index])

# evaluator = CertaintyEvaluator(dim_size=8)
# temp_trained = np.array([
#     [0.3154034476862483, 0.5360381805925384, 0.29415415576975734, 0.41564362139024863, 0.0009226986529072895, 0.0, 1.0, 1.0],
#     [0.0020524509284181327, 0.31553038542606043, 0.38936512149904956, 0.23431858200615302, 0.31730576054417925, 1.0, 0.0, 1.0],
#     [0.21163121140647775, 0.005259250315010404, 0.40351632403549714, 0.12371384056360793, 0.538282230524794, 1.0, 0.0, 1.0],
#     [0.171651700163, 0.005259250315010401, 0.29360574386581373, 0.002886796630634839, 0.41779397487933095, 1.0, 0.0, 1.0],
#     [0.16817437357151077, 0.1682396500902077, 0.29974123531166, 0.005739072817693105, 0.42187535923997993, 0.0, 0.0, 1.0],
#     [0.41423271818385876, 0.4602122522386658, 0.00505523111345879, 0.2994150801271991, 0.29332546006768473, 0.0, 0.0, 1.0]
# ])
# list_of_c = []
# for path in perception_for_goal_:
#     for point in path:
#         max_certainty = float('-inf')
#         best_goal = None
#         for trained_goal in temp_trained:
#             traces=evaluator.get_traces_for_goal(trained_goal)
#             p_traces = [trace for trace in traces["p_traces"] if trace]
#             w_traces = [trace for trace in traces["w_traces"] if trace]
#             n_traces = [trace for trace in traces["n_traces"] if trace]
#             c = evaluator.calculate_certainty(point, p_traces=p_traces, n_traces=n_traces, w_traces=w_traces)
#             if c < 0.6:
#                 continue
#             if c >= max_certainty:
#                 max_certainty = c
#                 best_goal = trained_goal
#         if best_goal is not None:
#             list_of_c.append(best_goal)
# print("Cesty s nejvyšší jistotou:", list_of_c)
    