"""Coordination network (Pacheco et al. ICWSM 2021), crypto case."""
from __future__ import annotations

import argparse

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .config import COORD_BIN, EDGE_QUANTILE, MIN_CHANNEL_SUPPORT
from .utils import get_logger

log = get_logger(__name__)


def build_channel_coin_matrix(pumps, bin_size=COORD_BIN):
    df = pumps.copy()
    df["bin"] = df["pump_ts"].dt.floor(bin_size)
    df["feature"] = df["symbol"].astype(str) + "|" + df["bin"].astype(str)
    mat = df.groupby(["channel_id", "feature"]).size().unstack(fill_value=0)
    support = (mat > 0).sum(axis=1)
    return mat.loc[support >= MIN_CHANNEL_SUPPORT]


def coordination_network(matrix, edge_quantile=EDGE_QUANTILE):
    X = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True).fit_transform(matrix.values)
    sim = cosine_similarity(X)
    np.fill_diagonal(sim, 0.0)
    iu = np.triu_indices_from(sim, k=1)
    weights = sim[iu]
    if weights.size == 0:
        return nx.Graph()
    cutoff = np.quantile(weights, edge_quantile)
    G = nx.Graph()
    G.add_nodes_from(matrix.index)
    for (i, j), w in zip(zip(*iu), weights):
        if w >= cutoff:
            G.add_edge(matrix.index[i], matrix.index[j], weight=float(w))
    return G


def louvain_communities(G):
    try:
        from networkx.algorithms.community import louvain_communities as lv
        comms = lv(G, weight="weight", seed=0)
    except Exception:
        comms = list(nx.connected_components(G))
    return {n: cid for cid, comm in enumerate(comms) for n in comm}


def cmd_run(_):
    raise NotImplementedError("TODO: load pumps.parquet, build, cluster")


def main():
    p = argparse.ArgumentParser(prog="pnd.networks")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.set_defaults(func=cmd_run)
    args = p.parse_args(); args.func(args)


if __name__ == "__main__":
    main()