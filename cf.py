import csv
import glob
import math
import os
import random
import sys

import numpy as np

MISSING = 99.0
RMIN = -10.0
RMAX = 10.0
RECOMMEND_CUTOFF = 5.0
N_NEIGHBORS = 30


def find_data_file(filename=None):
    if filename is not None and os.path.exists(filename):
        return filename

    name = "jester-data-1.csv"

    if os.path.exists(name):
        return name

    raise FileNotFoundError(
        "Could not find jester-data-1.csv. Put it in this folder."
    )


def load_ratings(filename=None):
    filename = find_data_file(filename)

    rows = []
    with open(filename, "r", newline="") as f:
        reader = csv.reader(f)
        for line in reader:
            if len(line) < 101:
                continue
            try:
                values = [float(x.strip()) for x in line[:101]]
            except ValueError:
                continue
            rows.append(values[1:101])

    return np.array(rows, dtype=float)


def clip_rating(x):
    if math.isnan(x) or math.isinf(x):
        return 0.0
    return float(max(RMIN, min(RMAX, x)))


def method_help_text():
    return "\n".join([
        "Collaborative filtering methods:",
        "  1: mean_utility",
        "  2: weighted_sum_cosine",
        "  3: weighted_sum_pearson",
        "  4: adjusted_weighted_sum_pearson",
        "  5: weighted_N_nn_cosine",
    ])


class CollaborativeFiltering:
    def __init__(self, filename=None):
        self.u = load_ratings(filename)
        self.M, self.n = self.u.shape
        self._precompute_stats()

        self.methods = {
            "1": ("mean_utility", self.mean_utility),
            "2": ("weighted_sum_cosine", self.weighted_sum_cosine),
            "3": ("weighted_sum_pearson", self.weighted_sum_pearson),
            "4": ("adjusted_weighted_sum_pearson", self.adjusted_weighted_sum_pearson),
            "5": ("weighted_N_nn_cosine", self.weighted_N_nn_cosine),
        }

    def _precompute_stats(self):
        rated = self.u != MISSING
        self.u_zero = np.where(rated, self.u, 0.0)

        self.user_count = rated.sum(axis=1)
        self.item_count = rated.sum(axis=0)
        total_count = rated.sum()
        self.global_avg = float(self.u_zero.sum() / total_count) if total_count > 0 else 0.0

        user_sum = self.u_zero.sum(axis=1)
        item_sum = self.u_zero.sum(axis=0)

        self.user_avg = np.where(
            self.user_count > 0, user_sum / np.maximum(self.user_count, 1), self.global_avg
        )
        self.item_avg = np.where(
            self.item_count > 0, item_sum / np.maximum(self.item_count, 1), self.global_avg
        )

        self.user_norm = np.linalg.norm(self.u_zero, axis=1)
        self.pearson_centered = self.u_zero - self.user_avg[:, None]
        self.pearson_norm = np.linalg.norm(self.pearson_centered, axis=1)
        self.valid_pairs = np.argwhere(rated)

    def method_help(self):
        return method_help_text()

    def get_method(self, method_id):
        method_id = str(method_id)
        if method_id in self.methods:
            return self.methods[method_id][1]
        for key, (name, func) in self.methods.items():
            if method_id == name:
                return func

    def _check_ids(self, UserId, ItemId):
        if UserId < 1 or UserId > self.M or ItemId < 1 or ItemId > self.n:
            raise ValueError("UserId or ItemId is out of range.")
        return UserId - 1, ItemId - 1

    def actual_rating(self, UserId, ItemId):
        c, s = self._check_ids(UserId, ItemId)
        return float(self.u[c, s])

    def valid_test_case(self, UserId, ItemId):
        try:
            c, s = self._check_ids(UserId, ItemId)
        except ValueError:
            return False
        return self.u[c, s] != MISSING

    def _with_hidden_rating(self, UserId, ItemId, predict_function):
        c, s = self._check_ids(UserId, ItemId)
        old_rating = self.u[c, s]
        if old_rating != MISSING:
            self.u[c, s] = MISSING
        try:
            prediction = predict_function(c, s)
        finally:
            self.u[c, s] = old_rating
        return clip_rating(prediction)

    def _utility_vector(self, c):
        row = self.u[c]
        return np.where(row == MISSING, 0.0, row)

    def _user_mean_now(self, c):
        row = self.u[c]
        rated = row != MISSING
        if rated.sum() == 0:
            return self.global_avg
        return float(row[rated].mean())

    def _item_mean_now(self, s):
        col = self.u[:, s]
        rated = col != MISSING
        if rated.sum() == 0:
            return self.global_avg
        return float(col[rated].mean())

    def _cosine_similarity(self, c):
        target = self._utility_vector(c)
        target_norm = np.linalg.norm(target)
        if target_norm == 0:
            return np.zeros(self.M)

        numerator = self.u_zero @ target
        denominator = self.user_norm * target_norm
        sim = np.divide(
            numerator,
            denominator,
            out=np.zeros(self.M),
            where=denominator != 0,
        )
        sim[c] = 0.0
        return sim

    def _pearson_similarity(self, c):
        target = self._utility_vector(c)
        target_avg = self._user_mean_now(c)
        target_centered = target - target_avg
        target_norm = np.linalg.norm(target_centered)
        if target_norm == 0:
            return np.zeros(self.M)

        numerator = self.pearson_centered @ target_centered
        denominator = self.pearson_norm * target_norm
        sim = np.divide(
            numerator,
            denominator,
            out=np.zeros(self.M),
            where=denominator != 0,
        )
        sim[c] = 0.0
        return sim

    def _weighted_prediction(self, c, s, sim, adjusted=False, N=None):
        candidates = np.where(sim != 0)[0]
        if len(candidates) == 0:
            return self._item_mean_now(s)

        if N is not None and len(candidates) > N:
            order = np.argsort(-np.abs(sim[candidates]))
            candidates = candidates[order[:N]]

        denominator = np.sum(np.abs(sim[candidates]))
        if denominator == 0:
            return self._item_mean_now(s)

        if adjusted:
            cbar = self._user_mean_now(c)
            values = self.u_zero[candidates, s] - self.user_avg[candidates]
            return cbar + np.sum(sim[candidates] * values) / denominator

        values = self.u_zero[candidates, s]
        return np.sum(sim[candidates] * values) / denominator

    # Method 1: mean utility over Cs
    def mean_utility(self, UserId, ItemId):
        return self._with_hidden_rating(UserId, ItemId, self._mean_utility)

    def _mean_utility(self, c, s):
        return self._item_mean_now(s)

    # Method 2: weighted sum with cosine similarity
    def weighted_sum_cosine(self, UserId, ItemId):
        return self._with_hidden_rating(UserId, ItemId, self._weighted_sum_cosine)

    def _weighted_sum_cosine(self, c, s):
        sim = self._cosine_similarity(c)
        return self._weighted_prediction(c, s, sim)

    # Method 3: weighted sum with Pearson correlation
    def weighted_sum_pearson(self, UserId, ItemId):
        return self._with_hidden_rating(UserId, ItemId, self._weighted_sum_pearson)

    def _weighted_sum_pearson(self, c, s):
        sim = self._pearson_similarity(c)
        return self._weighted_prediction(c, s, sim)

    # Method 4: adjusted weighted sum with Pearson correlation
    def adjusted_weighted_sum_pearson(self, UserId, ItemId):
        return self._with_hidden_rating(UserId, ItemId, self._adjusted_weighted_sum_pearson)

    def _adjusted_weighted_sum_pearson(self, c, s):
        sim = self._pearson_similarity(c)
        return self._weighted_prediction(c, s, sim, adjusted=True)

    # Method 5: weighted N nearest neighbors with cosine similarity
    def weighted_N_nn_cosine(self, UserId, ItemId):
        return self._with_hidden_rating(UserId, ItemId, self._weighted_N_nn_cosine)

    def _weighted_N_nn_cosine(self, c, s):
        sim = self._cosine_similarity(c)
        return self._weighted_prediction(c, s, sim, N=N_NEIGHBORS)


def compute_metrics(results):
    if not results:
        return {
            "MAE": 0.0,
            "RR": 0,
            "RN": 0,
            "FP": 0,
            "NN": 0,
            "precision": 0.0,
            "recall": 0.0,
            "F1": 0.0,
            "accuracy": 0.0,
        }

    errors = [abs(r[4]) for r in results]
    MAE = sum(errors) / len(errors)

    RR = RN = FP = NN = 0
    for UserId, ItemId, actual, predicted, delta in results:
        relevant = actual >= RECOMMEND_CUTOFF
        recommended = predicted >= RECOMMEND_CUTOFF
        if relevant and recommended:
            RR += 1
        elif relevant and not recommended:
            RN += 1
        elif not relevant and recommended:
            FP += 1
        else:
            NN += 1

    precision = RR / (RR + FP) if (RR + FP) else 0.0
    recall = RR / (RR + RN) if (RR + RN) else 0.0
    F1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (RR + NN) / len(results) if results else 0.0

    return {
        "MAE": MAE,
        "RR": RR,
        "RN": RN,
        "FP": FP,
        "NN": NN,
        "precision": precision,
        "recall": recall,
        "F1": F1,
        "accuracy": accuracy,
    }


def print_results(results):
    print("userID,itemID,Actual_Rating,Predicted_Rating,Delta_Rating")
    for UserId, ItemId, actual, predicted, delta in results:
        print(f"{UserId},{ItemId},{actual:.2f},{predicted:.2f},{delta:.2f}")

    m = compute_metrics(results)
    print(f"MAE,{m['MAE']:.4f}")
    print("Confusion Matrix")
    print("Actual,Recommended,Not Recommended")
    print(f"Relevant,{m['RR']},{m['RN']}")
    print(f"Not Relevant,{m['FP']},{m['NN']}")
    print(f"Precision,{m['precision']:.4f}")
    print(f"Recall,{m['recall']:.4f}")
    print(f"F1,{m['F1']:.4f}")
    print(f"Overall Accuracy,{m['accuracy']:.4f}")
    return m


def evaluate_cases(cf, method, cases):
    predict = cf.get_method(method)
    results = []
    for UserId, ItemId in cases:
        if not cf.valid_test_case(UserId, ItemId):
            print(f"Skipping invalid test case: {UserId},{ItemId}", file=sys.stderr)
            continue
        actual = cf.actual_rating(UserId, ItemId)
        predicted = predict(UserId, ItemId)
        delta = actual - predicted
        results.append((UserId, ItemId, actual, predicted, delta))
    return results


def evaluate_list(cf, method, filename):
    cases = []
    with open(filename, "r", newline="") as f:
        reader = csv.reader(f)
        for line in reader:
            if len(line) < 2:
                continue
            try:
                UserId = int(line[0].strip())
                ItemId = int(line[1].strip())
            except ValueError:
                continue
            cases.append((UserId, ItemId))

    results = evaluate_cases(cf, method, cases)
    print_results(results)


def evaluate_random(cf, method, size, repeats):
    all_MAE = []
    for r in range(repeats):
        cases = []
        for i in range(size):
            c, s = random.choice(cf.valid_pairs)
            cases.append((int(c) + 1, int(s) + 1))

        print(f"Run,{r + 1}")
        results = evaluate_cases(cf, method, cases)
        metrics = print_results(results)
        all_MAE.append(metrics["MAE"])

    if all_MAE:
        print(f"MAE Mean,{np.mean(all_MAE):.4f}")
        print(f"MAE Standard Deviation,{np.std(all_MAE):.4f}")
