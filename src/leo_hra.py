import networkx as nx
import numpy as np
import random
import os
import csv
import itertools
import math
import importlib.util
import time
from pathlib import Path
from math import radians, cos, sin, log1p
from collections import defaultdict
from sgp4.api import Satrec

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "src" / "config.py"
ATTACK_SEVERITY = 1.0
ATTACK_ALPHA = 1.0
RANDOM_SEED = None
ISL_MAX_NEIGHBOR_DIST = 5000.0
BEAM_CAPACITY_INFINITE = 20000.0
SAT_CAP_LOGNORM_SIGMA = 0.1
NUM_FLOWS = 5000
TARGET_LOAD = 0.98
FLOW_HOPS_SAMPLE_SIZE = 0
CAPACITY_FACTOR = 0.75
REROUTING_DELTA = 0.60
ATTACK_SIMULATION_TRAIN_FLOW_COUNT = 5000
ATTACK_SIMULATION_ATTACK_FLOW_COUNT = 7000
SNAPSHOT_STATS_CSV = "Leo_Snapshot_Stats.csv"
DEFAULT_OUTPUT_DIR = "results/LEO-HRA-Main"

REQUIRED_CONFIG_KEYS = {
    "TLE_LOCAL_PATH",
    "RUN_HBC_CALCULATION",
    "RUN_ATTACK_SIMULATION",
    "ACTIVE_BEAMS",
    "USER_TOPK",
    "USER_CANDIDATE_K",
    "USER_TOTAL",
    "GW_VISIBLE_K",
    "ACTIVE_SAT_MODE",
    "ACTIVE_SAT_NEIGHBORS",
    "ISL_NEIGHBORS",
    "SAT_MAX_GW_LINKS",
    "ACTIVE_SAT_HOPS",
    "MIN_ELEVATION",
    "HBC_CALCULATION_TIME_SAMPLES",
    "HBC_BETA1",
    "HBC_BETA2",
    "HBC_BETA3",
    "CIR_CAPACITY_DEGRADATION_RATIOS",
    "UIR_HARD_OUTAGE_RATIO",
    "ATTACK_SIMULATION_FRACTION_STEP",
    "ATTACK_SIMULATION_FRACTION_MAX",
    "ATTACK_SIMULATION_RUNS",
    "TIME_TICKS",
    "SNAPSHOT_STATS",
}
OPTIONAL_CONFIG_KEYS = {
    "OUTPUT_DIR",
}
CONFIG = {}
OUTPUT_DIR = None

SGB_TYPES = {"sat", "gateway", "user_beam", "feeder_beam"}
HBC_DEFINITION = "temporal_service_dependency_hypergraph_v1"
HBC_MAX_PATHS_SCANNED = 50
HBC_MAX_STRETCH_CANDIDATES = 30
HBC_SELECTED_PATHS = 3
HBC_PATH_STRETCH = 1.5
HBC_OVERLAP_THRESHOLD = 0.6
HBC_PATH_LAMBDA = 2.0
HBC_BETA_DEFAULTS = (0.5, 0.3, 0.2)
HBC_USER_SCOPE_DEFAULT = "full"
EVAL_USER_SCOPE_DEFAULT = "full"


def _get_constellation_setting():
    return "tle"


def _normalize_constellation_setting(_value):
    """Normalize legacy cache metadata to the only supported Starlink/TLE mode."""
    return "tle"


def _get_hbc_user_scope():
    return HBC_USER_SCOPE_DEFAULT


def _get_eval_user_scope():
    return EVAL_USER_SCOPE_DEFAULT


def _get_hbc_betas():
    _ensure_config_loaded()
    values = []
    for idx, default in enumerate(HBC_BETA_DEFAULTS, start=1):
        key = f"HBC_BETA{idx}"
        raw_value = CONFIG.get(key, os.environ.get(key, default))
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a finite non-negative number; got {raw_value!r}")
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite non-negative number; got {raw_value!r}")
        values.append(value)
    if abs(sum(values) - 1.0) > 1e-9:
        raise ValueError(
            "HBC_BETA1 + HBC_BETA2 + HBC_BETA3 must equal 1.0; "
            f"got {tuple(values)!r}"
        )
    return tuple(values)


def _resolve_project_path(path):
    if path is None:
        return None
    if isinstance(path, Path):
        path = str(path)
    if os.path.isabs(path):
        return path
    return str(PROJECT_ROOT / path)

def _load_config(path):
    if path is None:
        return {}
    path = _resolve_project_path(path)
    if not path or not os.path.exists(path):
        return {}
    spec = importlib.util.spec_from_file_location("leo_hra_config", path)
    if spec is None or spec.loader is None:
        return {}
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = {}
    for key in REQUIRED_CONFIG_KEYS | OPTIONAL_CONFIG_KEYS:
        if hasattr(mod, key):
            cfg[key] = getattr(mod, key)
    return cfg

def apply_config(path=None, use_default=True):
    global CONFIG, OUTPUT_DIR
    if path is None and use_default:
        cfg = _load_config(DEFAULT_CONFIG_PATH)
    elif path is None:
        cfg = {}
    else:
        cfg = _load_config(path)
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"Missing config keys in {path or DEFAULT_CONFIG_PATH}: {', '.join(missing)}")
    CONFIG = cfg
    OUTPUT_DIR = str(CONFIG.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR))

def apply_config_dict(cfg):
    global CONFIG, OUTPUT_DIR
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"Missing config keys: {', '.join(missing)}")
    CONFIG = dict(cfg)
    OUTPUT_DIR = str(CONFIG.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR))

def _ensure_config_loaded():
    if not CONFIG:
        apply_config()

def _get_config(key):
    _ensure_config_loaded()
    if key not in CONFIG:
        raise KeyError(f"Missing config key: {key}")
    return CONFIG[key]


class RealDataManager:
    def __init__(self):
                                                                
        self.REAL_CITIES = [
            ("Tokyo", 35.6895, 139.6917, 37.4, 0.2),
            ("Sao Paulo", -23.5505, -46.6333, 22.0, 0.3),
            ("New York", 40.7128, -74.0060, 18.8, 1.0),
            ("London", 51.5074, -0.1278, 9.6, 0.8),
            ("Los Angeles", 34.0522, -118.2437, 12.7, 1.0),
            ("Paris", 48.8566, 2.3522, 11.0, 0.8),
            ("Sydney", -33.8688, 151.2093, 5.3, 0.8),
            ("Singapore", 1.3521, 103.8198, 5.9, 0.7),
        ]
                                                             
        self.GATEWAYS = [
            ("NorthAmerica_West", 47.67, -122.12),
            ("NorthAmerica_East", 40.71, -74.00),
            ("NorthAmerica_South", 32.77, -96.79),
            ("Europe_West", 51.50, -0.12),
            ("Europe_Central", 50.11, 8.68),
            ("Asia_East", 35.68, 139.69),
            ("Asia_South", 1.35, 103.82),
            ("Oceania", -33.86, 151.20),
            ("SouthAmerica", -33.44, -70.66),
            ("Africa", -33.92, 18.42),
        ]

    def get_tle_data(self):
        local_path = _resolve_project_path(_get_config("TLE_LOCAL_PATH"))
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"Missing local TLE file: {local_path}")
        with open(local_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f.read().split("\n") if l.strip()]
        return lines

class SatellitePropagator:
   
    def __init__(self):
        self.R_EARTH = 6371.0 

    def _gmst_rad(self, jd):
        t = (jd - 2451545.0) / 36525.0
        gmst_deg = (
            280.46061837
            + 360.98564736629 * (jd - 2451545.0)
            + 0.000387933 * t * t
            - (t * t * t) / 38710000.0
        )
        return np.deg2rad(gmst_deg % 360.0)

    def _teme_to_ecef(self, r_teme, jd):
        gmst = self._gmst_rad(jd)
        cos_t = np.cos(gmst)
        sin_t = np.sin(gmst)
        x = cos_t * r_teme[0] + sin_t * r_teme[1]
        y = -sin_t * r_teme[0] + cos_t * r_teme[1]
        z = r_teme[2]
        return np.array([x, y, z])

    def get_pos(self, sat, t_min):
        jd = sat.jdsatepoch + (sat.jdsatepochF + t_min/1440.0)
        e, r, v = sat.sgp4(jd, 0.0)                     
        if e != 0: return None
        r_teme = np.array(r)
                                                                         
        return self._teme_to_ecef(r_teme, jd)

def set_global_seed(seed):
                                                      
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    print(f"[System] Global random seed set to: {seed}")

def warn_if_unset_hash_seed():
    if os.environ.get("PYTHONHASHSEED") != "0":
        print("[System] PYTHONHASHSEED is not 0; set it for stronger reproducibility.")

                                            
                     
                                            

class LeoHypergraphSim:
    def __init__(self):
        self.SEED = RANDOM_SEED
        set_global_seed(self.SEED)
        self.data_mgr = RealDataManager()
        self.prop = SatellitePropagator()
        self.G = nx.Graph()
        self.satellites = []
        self.users = []
        self.gateways = []
        self.hyperedges = []                                   
        self._snapshot_stats_written = set()
        
              
        self.MAX_ISL_DIST = ISL_MAX_NEIGHBOR_DIST
        self.MIN_ELEV = float(_get_config("MIN_ELEVATION"))
        self.ACTIVE_BEAMS = _get_config("ACTIVE_BEAMS")
        self.FEEDER_BEAMS = _get_config("SAT_MAX_GW_LINKS")
        self.LAT_BUFFER = 20.0
        self.LON_BUFFER = 30.0
        
        self._init_satellites()
        self._init_gateways()
        self._init_ground_users()
        
    def _init_satellites(self):
        lines = self.data_mgr.get_tle_data()
        sigma_val = SAT_CAP_LOGNORM_SIGMA
        if isinstance(sigma_val, str):
            sigma_val = sigma_val.strip()
        if isinstance(sigma_val, (list, tuple, np.ndarray)):
            sigma_val = sigma_val[0] if len(sigma_val) > 0 else 0.0
        sigma = float(sigma_val)
        mu = -0.5 * sigma * sigma
        for i in range(0, len(lines)-2, 3):
            sat = Satrec.twoline2rv(lines[i+1], lines[i+2])
            cap_scale = float(np.random.lognormal(mean=mu, sigma=sigma))
            self.satellites.append({
                'id': lines[i].strip(),
                'obj': sat,
                'cap_scale': cap_scale,
            })
        self.tle_satellite_count = len(self.satellites)
        print(f"[TLE] Parsed Starlink satellites: {self.tle_satellite_count}")
            

    def _geo_to_ecef(self, lat, lon):
        rad_lat, rad_lon = radians(lat), radians(lon)
        x = 6371 * cos(rad_lat) * cos(rad_lon)
        y = 6371 * cos(rad_lat) * sin(rad_lon)
        z = 6371 * sin(rad_lat)
        return np.array([x, y, z])

    def _lon_in_range(self, lon, center, buffer_deg):
        diff = (lon - center + 180.0) % 360.0 - 180.0
        return abs(diff) <= buffer_deg

    def _is_in_region(self, lat, lon):
        for _, city_lat, city_lon, _, _ in self.data_mgr.REAL_CITIES:
            if abs(lat - city_lat) <= self.LAT_BUFFER and self._lon_in_range(lon, city_lon, self.LON_BUFFER):
                return True
        return False

    def _init_gateways(self):
        for name, lat, lon in self.data_mgr.GATEWAYS:
            pos = self._geo_to_ecef(lat, lon)
            self.gateways.append({
                'id': f"GW_{name}",
                'pos': pos,
                'lat': lat,
                'lon': lon,
                'capacity': 50000.0,
            })

    def _init_ground_users(self):
        from scipy.spatial import cKDTree

        total_users = int(_get_config("USER_TOTAL"))
        gw_coords = [g['pos'] for g in self.gateways]
        gw_tree = cKDTree(gw_coords) if gw_coords else None

        eligible_cities = [c for c in self.data_mgr.REAL_CITIES if c[4] > 0]
        total_users = total_users
        if total_users <= 0:
            return

        total_pop = sum(c[3] for c in eligible_cities)
        if total_pop <= 0:
            return

        raw_counts = []
        for name, lat, lon, pop, adoption in eligible_cities:
            raw_counts.append(total_users * (pop / total_pop))

        counts = [int(x) for x in raw_counts]
        remainder = total_users - sum(counts)
        if remainder > 0:
            frac = [(i, raw_counts[i] - counts[i]) for i in range(len(counts))]
            frac.sort(key=lambda x: x[1], reverse=True)
            for i in range(remainder):
                counts[frac[i][0]] += 1

        for (name, lat, lon, pop, adoption), count in zip(eligible_cities, counts):
            if count <= 0:
                continue
            pop_per_user = pop / count
            pop_weight = 1.0 + (pop / 20.0)
            for idx in range(count):
                jitter_lat = lat + np.random.normal(0, 2.0)
                jitter_lon = lon + np.random.normal(0, 2.0)
                pos = self._geo_to_ecef(jitter_lat, jitter_lon)
                uid = f"U_{name}_{idx:02d}"

                gateway_id = None
                if gw_tree is not None:
                    _, gw_idx = gw_tree.query(pos)
                    gateway_id = self.gateways[gw_idx]['id']

                self.users.append({
                    'id': uid,
                    'pos': pos,
                    'lon': jitter_lon,
                    'pop': pop_per_user,
                    'pop_weight': pop_weight,
                    'adoption': adoption,
                    'gateway': gateway_id,
                })

    def _filter_nodes_by_types(self, node_ids, type_set):
        return [n for n in node_ids if n in self.G and self.G.nodes[n].get("type") in type_set]

    def _build_user_weight_map(self):
        weight_map = {}

        def get_attr(obj, name, default=None):
            if isinstance(obj, dict):
                return obj.get(name, default)
            return getattr(obj, name, default)

        def safe_float(value):
            try:
                val = float(value)
                if np.isfinite(val):
                    return val
            except Exception:
                pass
            return None

        for user in getattr(self, "users", []) or []:
            user_id = get_attr(user, "id")
            if user_id is None:
                continue

            pop = safe_float(get_attr(user, "pop"))
            adoption = safe_float(get_attr(user, "adoption"))
            pop_weight = safe_float(get_attr(user, "pop_weight"))

            if pop is not None and adoption is not None:
                weight = pop * adoption
            elif pop_weight is not None and adoption is not None:
                weight = pop_weight * adoption
            else:
                weight = 1.0

            if not np.isfinite(weight):
                weight = 1.0
            weight_map[user_id] = max(0.0, float(weight))

        return weight_map

    def _build_user_split_map(self):
        cached = getattr(self, "hbc_user_split_map", None)
        if cached is not None:
            return cached

        def get_attr(obj, name, default=None):
            if isinstance(obj, dict):
                return obj.get(name, default)
            return getattr(obj, name, default)

        def city_from_user(user_id, user):
            city = get_attr(user, "city")
            if city:
                return str(city)
            text = str(user_id)
            if text.startswith("U_"):
                body = text[2:]
                if "_" in body:
                    return body.rsplit("_", 1)[0]
                return body
            return "unknown"

        weight_map = self._build_user_weight_map()
        split_map = {}
        for user in getattr(self, "users", []) or []:
            user_id = get_attr(user, "id")
            if user_id is None or user_id in split_map:
                continue
            split_map[user_id] = {
                "user_id": user_id,
                "city": city_from_user(user_id, user),
                "gateway": str(get_attr(user, "gateway", "") or ""),
                "user_weight": max(0.0, float(weight_map.get(user_id, 1.0))),
                "split": "full",
                "weight_bin": "",
            }
        self.hbc_user_split_map = split_map
        return split_map

    def _nodes_by_type(self, G, node_type):
        if G is None:
            return set()
        try:
            return {n for n, attr in G.nodes(data=True) if attr.get("type") == node_type}
        except Exception:
            return set()

    def _connected_users_to_gateways(self, G):
        if G is None:
            return set()
        try:
            if len(G) == 0:
                return set()
        except Exception:
            return set()

        gateways = self._nodes_by_type(G, "gateway")
        users = self._nodes_by_type(G, "user")
        if not gateways or not users:
            return set()

        try:
            if not G.is_directed():
                connected_users = set()
                for component in nx.connected_components(G):
                    component = set(component)
                    if component & gateways:
                        connected_users.update(component & users)
                return connected_users

            search_graph = G.reverse(copy=False)
            seen = set(gateways)
            queue = list(gateways)
            idx = 0
            while idx < len(queue):
                node = queue[idx]
                idx += 1
                for neighbor in search_graph.neighbors(node):
                    if neighbor in seen:
                        continue
                    seen.add(neighbor)
                    queue.append(neighbor)
            return users & seen
        except Exception:
            return set()

    def _select_evaluation_user_cohort(self, baseline_graph, baseline_connected_users):
        baseline_connected_users = set(baseline_connected_users or set())
        graph_users = self._nodes_by_type(baseline_graph, "user")
        eligible_users = set(graph_users)
        baseline_total_users = len(eligible_users)
        if baseline_total_users <= 0:
            baseline_total_users = len(getattr(self, "users", []) or [])
        return (
            baseline_connected_users & eligible_users,
            eligible_users,
            baseline_total_users,
        )

    def _compute_user_impact_metrics(
        self,
        baseline_connected_users,
        attack_connected_users,
        user_weight_map,
        baseline_total_users=None,
    ):
        baseline_connected_users = set(baseline_connected_users or set())
        attack_connected_users = set(attack_connected_users or set())
        user_weight_map = user_weight_map or {}

        baseline_connected_count = len(baseline_connected_users)
        if baseline_total_users is None:
            baseline_total_users = baseline_connected_count
        baseline_total_users = int(max(0, baseline_total_users))
        baseline_connectivity_ratio = (
            baseline_connected_count / baseline_total_users
            if baseline_total_users > 0
            else 0.0
        )

        disconnected = baseline_connected_users - attack_connected_users
        disconnected_count = len(disconnected)

        def user_weight(user_id):
            try:
                weight = float(user_weight_map.get(user_id, 1.0))
                if np.isfinite(weight):
                    return max(0.0, weight)
            except Exception:
                pass
            return 1.0

        baseline_connected_weight = sum(user_weight(uid) for uid in baseline_connected_users)
        disconnected_weight = sum(user_weight(uid) for uid in disconnected)

        uir = disconnected_count / baseline_connected_count if baseline_connected_count > 0 else 0.0
        wuir = (
            disconnected_weight / baseline_connected_weight
            if baseline_connected_weight > 0
            else 0.0
        )

        return {
            "baseline_connected_users_count": baseline_connected_count,
            "baseline_total_users": baseline_total_users,
            "baseline_connectivity_ratio": baseline_connectivity_ratio,
            "baseline_connected_weight": baseline_connected_weight,
            "disconnected_users": disconnected_count,
            "disconnected_weight": disconnected_weight,
            "uir": uir,
            "wuir": wuir,
        }


    def _compute_pre_failure_hbc_for_snapshot(self, G, time_min):
        snapshot_started = time.perf_counter()
        eps = 1e-12
        hbc_user_scope = _get_hbc_user_scope()
        constellation_setting = _get_constellation_setting()
        beta1, beta2, beta3 = _get_hbc_betas()
        node_ids = [
            node
            for node, attr in G.nodes(data=True)
            if attr.get("type") in SGB_TYPES
        ] if G is not None else []
        physical_degree = {
            node: float(G.degree(node)) for node in node_ids
        } if G is not None else {}
        exposure = {node: 0.0 for node in node_ids}
        fragility = {node: 0.0 for node in node_ids}
        load_pressure = {node: 0.0 for node in node_ids}
        split_map = self._build_user_split_map()
        connected_users = self._connected_users_to_gateways(G)
        gateways = self._nodes_by_type(G, "gateway")
        graph_users = self._nodes_by_type(G, "user")

        hyperedge_rows = []
        user_diagnostics = []
        hf_numerator = {node: 0.0 for node in node_ids}
        hf_denominator = {node: 0.0 for node in node_ids}
        d_min = 1.0
        d_max = 0.0
        max_q_sum_error = 0.0
        max_edge_weight_error = 0.0
        max_edge_ratio_error = 0.0
        original_hyper_cost_edges_before = (
            sum(1 for _, _, attr in G.edges(data=True) if "hyper_cost" in attr)
            if G is not None
            else 0
        )
        temp_original_edges_cost_one = True
        temp_sink_edges_cost_zero = True
        hbc_users = [
            user_id
            for user_id in sorted(graph_users, key=str)
            if user_id in connected_users
        ]

        if G is not None and len(G) > 0 and gateways and hbc_users:
            G_temp = G.copy()
            nx.set_edge_attributes(G_temp, 1.0, "hyper_cost")
            sink_base = "__GW_SUPER_SINK__"
            super_sink = sink_base
            suffix = 1
            while super_sink in G_temp:
                super_sink = f"{sink_base}_{suffix}"
                suffix += 1
            G_temp.add_node(super_sink, type="hbc_super_sink")
            for gateway in sorted(gateways, key=str):
                G_temp.add_edge(
                    gateway,
                    super_sink,
                    hyper_cost=0.0,
                    type="hbc_super_sink",
                )
            temp_original_edges_cost_one = all(
                float(G_temp[left][right].get("hyper_cost", float("nan"))) == 1.0
                for left, right in G.edges()
            )
            temp_sink_edges_cost_zero = all(
                float(G_temp[gateway][super_sink].get("hyper_cost", float("nan"))) == 0.0
                for gateway in gateways
            )

            def path_cost(path):
                return float(sum(
                    float(G_temp[path[idx]][path[idx + 1]].get("hyper_cost", 1.0))
                    for idx in range(len(path) - 1)
                ))

            def jaccard(left, right):
                union = left | right
                return len(left & right) / len(union) if union else 0.0

            for user_id in hbc_users:
                started = time.perf_counter()
                paths_scanned = 0
                candidates = []
                shortest_cost = None
                stop_reason = "exhausted"
                pool_truncated = False

                try:
                    path_iter = nx.shortest_simple_paths(
                        G_temp,
                        user_id,
                        super_sink,
                        weight="hyper_cost",
                    )
                    while True:
                        if paths_scanned >= HBC_MAX_PATHS_SCANNED:
                            stop_reason = "max_paths_scanned"
                            pool_truncated = True
                            break
                        try:
                            path_with_sink = next(path_iter)
                        except StopIteration:
                            stop_reason = "exhausted"
                            break

                        paths_scanned += 1
                        cost = path_cost(path_with_sink)
                        if shortest_cost is None:
                            shortest_cost = cost
                        if shortest_cost is None or shortest_cost <= 0:
                            stop_reason = "exhausted"
                            candidates = []
                            break
                        if cost > HBC_PATH_STRETCH * shortest_cost + eps:
                            stop_reason = "stretch_exceeded"
                            break

                        service_path = list(path_with_sink[:-1])
                        if not service_path:
                            continue
                        gateway_id = service_path[-1]
                        if G.nodes[gateway_id].get("type") != "gateway":
                            continue
                        if any(
                            G.nodes[node].get("type") == "gateway"
                            for node in service_path[:-1]
                        ):
                            continue
                        sgb_nodes = [
                            node
                            for node in service_path
                            if node in G and G.nodes[node].get("type") in SGB_TYPES
                        ]
                        sgb_set = set(sgb_nodes)
                        sgb_without_gateway = {
                            node
                            for node in sgb_set
                            if G.nodes[node].get("type") != "gateway"
                        }
                        candidates.append(
                            {
                                "nodes": service_path,
                                "sgb_nodes": sgb_nodes,
                                "sgb_set": sgb_set,
                                "sgb_without_gateway": sgb_without_gateway,
                                "gateway_id": gateway_id,
                                "cost": cost,
                            }
                        )
                        if len(candidates) >= HBC_MAX_STRETCH_CANDIDATES:
                            stop_reason = "max_stretch_candidates"
                            pool_truncated = True
                            break
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    stop_reason = "exhausted"

                selected = []
                for candidate in candidates:
                    if not selected:
                        selected.append(
                            {
                                **candidate,
                                "max_overlap_to_selected": 0.0,
                                "overlap_without_gateway": 0.0,
                            }
                        )
                    else:
                        overlaps = [
                            jaccard(candidate["sgb_set"], chosen["sgb_set"])
                            for chosen in selected
                        ]
                        if max(overlaps, default=0.0) > HBC_OVERLAP_THRESHOLD + eps:
                            continue
                        no_gateway_overlaps = [
                            jaccard(
                                candidate["sgb_without_gateway"],
                                chosen["sgb_without_gateway"],
                            )
                            for chosen in selected
                        ]
                        selected.append(
                            {
                                **candidate,
                                "max_overlap_to_selected": max(overlaps, default=0.0),
                                "overlap_without_gateway": max(
                                    no_gateway_overlaps,
                                    default=0.0,
                                ),
                            }
                        )
                    if len(selected) >= HBC_SELECTED_PATHS:
                        break

                selected_count = len(selected)
                user_weight = max(
                    0.0,
                    float(split_map.get(user_id, {}).get("user_weight", 1.0)),
                )
                q_values = []
                edge_weights = []
                if selected_count > 0:
                    base_cost = selected[0]["cost"]
                    logits = [
                        -HBC_PATH_LAMBDA * (candidate["cost"] / base_cost - 1.0)
                        for candidate in selected
                    ]
                    max_logit = max(logits)
                    exp_logits = [math.exp(logit - max_logit) for logit in logits]
                    exp_total = sum(exp_logits)
                    q_values = [value / exp_total for value in exp_logits]
                    if len(q_values) == 1:
                        q_values[0] = 1.0
                    else:
                        q_values[-1] = 1.0 - sum(q_values[:-1])
                        if -1e-15 <= q_values[-1] < 0:
                            q_values[-1] = 0.0
                            q_total = sum(q_values)
                            q_values = [value / q_total for value in q_values]
                            q_values[-1] = 1.0 - sum(q_values[:-1])
                    if q_values[-1] < 0:
                        raise ValueError(f"Negative path probability for user {user_id}")

                    if user_weight > 0:
                        edge_weights = [
                            user_weight * q_values[idx]
                            for idx in range(selected_count - 1)
                        ]
                        edge_weights.append(user_weight - sum(edge_weights))
                    else:
                        edge_weights = [0.0 for _ in selected]

                    q_error = abs(sum(q_values) - 1.0)
                    edge_error = abs(sum(edge_weights) - user_weight)
                    tolerance = 1e-12 * max(1.0, abs(user_weight))
                    if q_error > 1e-12 or edge_error > tolerance:
                        raise ValueError(
                            f"Hyperedge weight conservation failed for user {user_id}"
                        )
                    max_q_sum_error = max(max_q_sum_error, q_error)
                    max_edge_weight_error = max(max_edge_weight_error, edge_error)
                    if user_weight > 0:
                        ratio_error = max(
                            abs(edge_weights[idx] / user_weight - q_values[idx])
                            for idx in range(selected_count)
                        )
                        max_edge_ratio_error = max(max_edge_ratio_error, ratio_error)

                    dependency = defaultdict(float)
                    for candidate, probability in zip(selected, q_values):
                        for node in candidate["sgb_set"]:
                            dependency[node] += probability
                    for node, dependency_value in dependency.items():
                        if dependency_value < -1e-12 or dependency_value > 1.0 + 1e-12:
                            raise ValueError(
                                f"Dependency probability out of range for {user_id}:{node}"
                            )
                        dependency_value = min(1.0, max(0.0, dependency_value))
                        d_min = min(d_min, dependency_value)
                        d_max = max(d_max, dependency_value)
                        exposure[node] += user_weight * dependency_value
                        if dependency_value > 0:
                            hf_numerator[node] += user_weight * dependency_value
                            hf_denominator[node] += user_weight

                    for path_rank, (candidate, probability, edge_weight) in enumerate(
                        zip(selected, q_values, edge_weights),
                        start=1,
                    ):
                        hyperedge_rows.append(
                            {
                                "time_min": time_min,
                                "user_id": user_id,
                                "hyperedge_id": f"{time_min}:{user_id}:p{path_rank}",
                                "path_rank": path_rank,
                                "paths_scanned": paths_scanned,
                                "pool_truncated": pool_truncated,
                                "stop_reason": stop_reason,
                                "candidate_count": len(candidates),
                                "selected_count": selected_count,
                                "path_cost": candidate["cost"],
                                "shortest_cost": shortest_cost,
                                "q": probability,
                                "user_weight": user_weight,
                                "edge_weight": edge_weight,
                                "gateway_id": candidate["gateway_id"],
                                "max_overlap_to_selected": candidate[
                                    "max_overlap_to_selected"
                                ],
                                "overlap_without_gateway": candidate[
                                    "overlap_without_gateway"
                                ],
                                "nodes": "|".join(map(str, candidate["nodes"])),
                                "sgb_nodes": "|".join(map(str, candidate["sgb_nodes"])),
                            }
                        )

                user_diagnostics.append(
                    {
                        "user_id": user_id,
                        "elapsed_sec": time.perf_counter() - started,
                        "paths_scanned": paths_scanned,
                        "candidate_count": len(candidates),
                        "selected_count": selected_count,
                        "pool_truncated": pool_truncated,
                        "stop_reason": stop_reason,
                    }
                )

        fragility = {
            node: (
                hf_numerator[node] / (hf_denominator[node] + eps)
                if hf_denominator[node] > 0
                else 0.0
            )
            for node in node_ids
        }
        fragility = {
            node: min(1.0, max(0.0, value if np.isfinite(value) else 0.0))
            for node, value in fragility.items()
        }
        max_exposure = max(exposure.values(), default=0.0)
        exposure_norm = {
            node: (value / (max_exposure + eps) if max_exposure > 0 else 0.0)
            for node, value in exposure.items()
        }

        for node in node_ids:
            attr = G.nodes[node]
            try:
                capacity = float(attr.get("capacity", 0.0) or 0.0)
            except (TypeError, ValueError):
                capacity = 0.0
            if not np.isfinite(capacity) or capacity <= 0:
                try:
                    capacity = float(attr.get("capacity_hw", 1.0) or 1.0)
                except (TypeError, ValueError):
                    capacity = 1.0
            if not np.isfinite(capacity) or capacity <= 0:
                capacity = 1.0
            pressure = exposure[node] / (capacity + eps)
            load_pressure[node] = pressure if np.isfinite(pressure) else 0.0

        max_load_pressure = max(load_pressure.values(), default=0.0)
        load_pressure_norm = {
            node: (
                value / (max_load_pressure + eps)
                if max_load_pressure > 0
                else 0.0
            )
            for node, value in load_pressure.items()
        }
        hbc_t = {}
        rows = []
        for node in node_ids:
            degree = physical_degree[node]
            if degree <= 0:
                hbc = 0.0
            else:
                hbc = (
                    beta1 * exposure_norm[node]
                    + beta2 * exposure_norm[node] * fragility[node]
                    + beta3 * load_pressure_norm[node]
                ) / math.log1p(degree)
            if not np.isfinite(hbc):
                hbc = 0.0
            hbc_t[node] = max(0.0, float(hbc))
            rows.append(
                {
                    "time_min": time_min,
                    "constellation_setting": constellation_setting,
                    "hbc_user_scope": hbc_user_scope,
                    "node": node,
                    "type": G.nodes[node].get("type", ""),
                    "physical_degree": degree,
                    "exposure": exposure[node],
                    "exposure_norm": exposure_norm[node],
                    "fragility": fragility[node],
                    "fragility_norm": fragility[node],
                    "load_pressure": load_pressure[node],
                    "load_pressure_raw": load_pressure[node],
                    "load_pressure_norm": load_pressure_norm[node],
                    "load_pressure_rel_norm": load_pressure_norm[node],
                    "hbc_t": hbc_t[node],
                }
            )

        diagnostics = {
            "time_min": time_min,
            "constellation_setting": constellation_setting,
            "hbc_user_scope": hbc_user_scope,
            "hbc_beta1": beta1,
            "hbc_beta2": beta2,
            "hbc_beta3": beta3,
            "hbc_connected_users": len(hbc_users),
            "elapsed_sec": time.perf_counter() - snapshot_started,
            "hyperedge_count": len(hyperedge_rows),
            "user_diagnostics": user_diagnostics,
            "max_q_sum_error": max_q_sum_error,
            "max_edge_weight_error": max_edge_weight_error,
            "max_edge_ratio_error": max_edge_ratio_error,
            "d_min": 0.0 if d_min == 1.0 and d_max == 0.0 else d_min,
            "d_max": d_max,
            "original_hyper_cost_edges_before": original_hyper_cost_edges_before,
            "original_hyper_cost_edges_after": (
                sum(1 for _, _, attr in G.edges(data=True) if "hyper_cost" in attr)
                if G is not None
                else 0
            ),
            "temp_original_edges_cost_one": temp_original_edges_cost_one,
            "temp_sink_edges_cost_zero": temp_sink_edges_cost_zero,
        }
        return {
            "physical_degree": physical_degree,
            "exposure": exposure,
            "exposure_norm": exposure_norm,
            "fragility": fragility,
            "fragility_norm": dict(fragility),
            "load_pressure": load_pressure,
            "load_pressure_raw": dict(load_pressure),
            "load_pressure_norm": load_pressure_norm,
            "load_pressure_rel_norm": dict(load_pressure_norm),
            "hbc_t": hbc_t,
            "rows": rows,
            "hyperedge_rows": hyperedge_rows,
            "diagnostics": diagnostics,
        }

    def _safe_corr(self, func, x_vals, y_vals):
        if len(x_vals) < 2:
            return 0.0
        try:
            res = func(x_vals, y_vals)
            if hasattr(res, "correlation"):
                val = float(res.correlation) if res.correlation is not None else 0.0
                return 0.0 if np.isnan(val) else val
            if isinstance(res, (tuple, list)) and len(res) > 0:
                val = float(res[0])
                return 0.0 if np.isnan(val) else val
            val = float(res)
            return 0.0 if np.isnan(val) else val
        except Exception:
            return 0.0

    def _auc(self, xs, ys):
        if len(xs) < 2 or len(ys) < 2:
            return 0.0
        try:
            return float(np.trapz(ys, xs))
        except Exception:
            return 0.0


    def build_snapshot(self, t_min):
                                                                        
        self.G.clear()
        sat_positions = {}
        sat_latlon = {}
        sat_cap_scale = {}

        for s in self.satellites:
            pos = self.prop.get_pos(s['obj'], t_min)
            if pos is not None:
                r = np.linalg.norm(pos)
                if r > 0:
                    lat = np.degrees(np.arcsin(pos[2] / r))
                    lon = np.degrees(np.arctan2(pos[1], pos[0]))
                else:
                    lat = 0.0
                    lon = 0.0
                sat_positions[s['id']] = pos
                sat_latlon[s['id']] = (lat, lon)
                sat_cap_scale[s['id']] = float(s.get("cap_scale", 1.0))

        sat_ids = list(sat_positions.keys())
        sat_ids_arr = np.array(sat_ids, dtype=object) if sat_ids else np.array([], dtype=object)
        sat_coords = np.array([sat_positions[sid] for sid in sat_ids]) if sat_ids else np.array([])
        sat_tree = None
        if len(sat_coords) > 0:
            from scipy.spatial import cKDTree
            sat_tree = cKDTree(sat_coords)

        user_topk = max(1, int(_get_config("USER_TOPK")))
        user_candidate_k = max(1, int(_get_config("USER_CANDIDATE_K")))
        gw_visible_k = max(1, int(_get_config("GW_VISIBLE_K")))
        active_mode_raw = str(_get_config("ACTIVE_SAT_MODE")).strip().upper()
        expand_modes = {"B", "EXPAND", "EXPANDED", "NEIGHBORS", "KNN"}
        strict_modes = {"A", "STRICT", "NO_EXPAND", "NONE", "OFF"}
        active_expand = active_mode_raw in expand_modes or active_mode_raw not in strict_modes
        active_neighbors = int(_get_config("ACTIVE_SAT_NEIGHBORS"))
        max_neighbor_dist = ISL_MAX_NEIGHBOR_DIST

        active_sats = set()
        user_selections = {}

        for u in self.users:
            candidates = []
            if sat_tree is not None and len(sat_coords) > 0:
                k = min(user_candidate_k, len(sat_coords))
                dists, indices = sat_tree.query(u['pos'], k=k)
                indices = np.atleast_1d(indices)
                dists = np.atleast_1d(dists)
                valid_mask = indices < len(sat_ids)
                indices = indices[valid_mask]
                dists = dists[valid_mask]
                if len(indices) > 0:
                    elevs = self._calc_elevation_batch(u['pos'], sat_coords[indices])
                    for sid, elev, dist in zip(sat_ids_arr[indices], elevs, dists):
                        if elev < self.MIN_ELEV:
                            continue
                        candidates.append((sid, elev, dist))

                if not candidates and len(sat_coords) > 0:
                    k_fallback = min(max(user_candidate_k * 3, 50), len(sat_coords))
                    dists, indices = sat_tree.query(u['pos'], k=k_fallback)
                    indices = np.atleast_1d(indices)
                    dists = np.atleast_1d(dists)
                    valid_mask = indices < len(sat_ids)
                    indices = indices[valid_mask]
                    dists = dists[valid_mask]
                    if len(indices) > 0:
                        elevs = self._calc_elevation_batch(u['pos'], sat_coords[indices])
                        for sid, elev, dist in zip(sat_ids_arr[indices], elevs, dists):
                            if elev < self.MIN_ELEV:
                                continue
                            candidates.append((sid, elev, dist))
            else:
                for sid, spos in sat_positions.items():
                    elev = self._calc_elevation(u['pos'], spos)
                    if elev < self.MIN_ELEV:
                        continue
                    dist = np.linalg.norm(u['pos'] - spos)
                    candidates.append((sid, elev, dist))

            if not candidates:
                continue
            candidates.sort(key=lambda x: (-x[1], x[2]))
            selected = candidates[:user_topk]
            user_selections[u['id']] = selected
            active_sats.update([sid for sid, _, _ in selected])

        gw_candidate_sats = set()
        if self.gateways and sat_tree is not None and len(sat_coords) > 0:
            for g in self.gateways:
                k_search = min(len(sat_coords), max(1, gw_visible_k * 3))
                while True:
                    visible = []
                    dists, indices = sat_tree.query(g['pos'], k=k_search)
                    indices = np.atleast_1d(indices)
                    dists = np.atleast_1d(dists)
                    valid_mask = indices < len(sat_ids)
                    indices = indices[valid_mask]
                    dists = dists[valid_mask]
                    if len(indices) > 0:
                        elevs = self._calc_elevation_batch(g['pos'], sat_coords[indices])
                        for sid, elev, dist in zip(sat_ids_arr[indices], elevs, dists):
                            if elev >= self.MIN_ELEV:
                                visible.append((sid, dist))
                    if len(visible) >= gw_visible_k or k_search >= len(sat_coords):
                        break
                    k_search = min(len(sat_coords), k_search * 2)

                if visible:
                    visible.sort(key=lambda x: x[1])
                    for sid, _ in visible[:gw_visible_k]:
                        gw_candidate_sats.add(sid)

        feeder_link_cache = {}
        feeder_ok_sats = set()
        potential_pool = active_sats | gw_candidate_sats
        if self.gateways and potential_pool:
            gateway_ids = [g['id'] for g in self.gateways]
            gateway_pos = [g['pos'] for g in self.gateways]
            for sid in sorted(potential_pool):
                sat_pos = sat_positions.get(sid)
                if sat_pos is None:
                    continue
                visible_gws = []
                for gw_id, gw_p in zip(gateway_ids, gateway_pos):
                    elev = self._calc_elevation(gw_p, sat_pos)
                    if elev >= self.MIN_ELEV:
                        dist = np.linalg.norm(sat_pos - gw_p)
                        visible_gws.append((gw_id, dist))
                if visible_gws:
                    visible_gws.sort(key=lambda x: x[1])
                    selected = visible_gws[:min(len(visible_gws), self.FEEDER_BEAMS)]
                    feeder_link_cache[sid] = selected
                    feeder_ok_sats.add(sid)

        active_sats = active_sats | feeder_ok_sats
        active_sats_pre = set(active_sats)
        if active_sats and active_expand and sat_tree is not None:
            id_to_idx = {sid: idx for idx, sid in enumerate(sat_ids)}
            expanded = set(active_sats)
            hops = max(1, int(_get_config("ACTIVE_SAT_HOPS")))
            frontier = set(active_sats)
            if active_neighbors > 0:
                for _ in range(hops):
                    if not frontier:
                        break
                    endpoint_indices = [id_to_idx[sid] for sid in sorted(frontier) if sid in id_to_idx]
                    if not endpoint_indices:
                        break
                    endpoint_coords = sat_coords[endpoint_indices]
                    k_query = min(active_neighbors + 1, len(sat_coords))
                    dists_batch, indices_batch = sat_tree.query(endpoint_coords, k=k_query)
                    indices_batch = np.atleast_2d(indices_batch)
                    dists_batch = np.atleast_2d(dists_batch)

                    new_frontier = set()
                    for i, neighbors in enumerate(indices_batch):
                        distances = dists_batch[i]
                        for n_idx, dist in zip(neighbors, distances):
                            if n_idx == endpoint_indices[i]:
                                continue
                            if dist > max_neighbor_dist:
                                continue
                            sid = sat_ids[n_idx]
                            if sid in expanded:
                                continue
                            expanded.add(sid)
                            new_frontier.add(sid)
                    frontier = new_frontier
            active_sats = expanded

        active_sat_ids = [sid for sid in sat_ids if sid in active_sats]
        beam_capacity = BEAM_CAPACITY_INFINITE
        feeder_capacity = beam_capacity
        base_cap = 80000.0

        for sid in active_sat_ids:
            pos = sat_positions.get(sid)
            if pos is None:
                continue
            lat, lon = sat_latlon.get(sid, (0.0, 0.0))
            cap_scale = sat_cap_scale.get(sid, 1.0)
            sat_cap = base_cap * cap_scale
            self.G.add_node(
                sid,
                type='sat',
                pos=pos,
                lat=lat,
                lon=lon,
                capacity=sat_cap,
                capacity_hw=sat_cap,
                load=0.0,
            )

        for g in self.gateways:
            self.G.add_node(
                g['id'],
                type='gateway',
                pos=g['pos'],
                capacity=g.get('capacity', 50000.0),
                capacity_hw=g.get('capacity', 50000.0),
                load=0.0,
            )

        feeder_map = {}
        for sid in active_sat_ids:
            fb_ids = []
            for k in range(1, self.FEEDER_BEAMS + 1):
                fb_id = f"{sid}_FB{k}"
                fb_ids.append(fb_id)
                if not self.G.has_node(fb_id):
                    self.G.add_node(
                        fb_id,
                        type='feeder_beam',
                        capacity=feeder_capacity,
                        capacity_hw=feeder_capacity,
                        load=0.0,
                    )
                if not self.G.has_edge(sid, fb_id):
                    self.G.add_edge(sid, fb_id, capacity=feeder_capacity, delay=0.0, load=0.0, type='internal')
            feeder_map[sid] = fb_ids

        if active_sat_ids:
            active_coords = np.array([sat_positions[sid] for sid in active_sat_ids])
            from scipy.spatial import cKDTree
            tree = cKDTree(active_coords)
            k_neighbors = max(1, int(_get_config("ISL_NEIGHBORS")))
            k_query = min(k_neighbors + 1, len(active_coords))
            dists, indices = tree.query(active_coords, k=k_query)
            if np.ndim(indices) == 1:
                indices = indices[:, None]
                dists = dists[:, None]
            ISL_LASER_CAPACITY = 40000.0
            for i, neighbors in enumerate(indices):
                u = active_sat_ids[i]
                for j_idx in range(1, len(neighbors)):
                    j = neighbors[j_idx]
                    dist = dists[i][j_idx]
                    if dist > max_neighbor_dist:
                        continue
                    v = active_sat_ids[j]
                    if not self._check_los(sat_positions[u], sat_positions[v]):
                        continue
                    if self.G.has_edge(u, v):
                        continue
                    cap_link = ISL_LASER_CAPACITY
                    delay = dist / 300000.0
                    self.G.add_edge(u, v, capacity=cap_link, distance=dist, delay=delay, load=0.0, type='isl')

        if self.gateways and active_sat_ids:
            gateway_ids = [g['id'] for g in self.gateways]
            gateway_pos = [g['pos'] for g in self.gateways]
            for sid in active_sat_ids:
                fb_ids = feeder_map.get(sid, [])
                if not fb_ids:
                    continue
                sat_pos = sat_positions.get(sid)
                if sat_pos is None:
                    continue
                selected = feeder_link_cache.get(sid)
                if selected is None:
                    visible = []
                    for gw_id, gw_pos in zip(gateway_ids, gateway_pos):
                        elev = self._calc_elevation(gw_pos, sat_pos)
                        if elev < self.MIN_ELEV:
                            continue
                        dist = np.linalg.norm(sat_pos - gw_pos)
                        visible.append((gw_id, dist))
                    if not visible:
                        continue
                    visible.sort(key=lambda x: x[1])
                    selected = visible[:min(len(visible), len(fb_ids))]
                    feeder_link_cache[sid] = selected
                for idx, (gw_id, dist) in enumerate(selected[:len(fb_ids)]):
                    fb_id = fb_ids[idx]
                    delay = dist / 300000.0
                    if not self.G.has_edge(fb_id, gw_id):
                        self.G.add_edge(
                            fb_id,
                            gw_id,
                            capacity=feeder_capacity,
                            distance=dist,
                            delay=delay,
                            load=0.0,
                            type='feeder_link',
                        )

        for u in self.users:
            selected = user_selections.get(u['id'])
            if not selected:
                continue
            if not self.G.has_node(u['id']):
                self.G.add_node(u['id'], type='user', capacity=1000.0, load=0.0)
            for sid, _, dist in selected:
                if sid not in active_sats:
                    continue
                s_pos = sat_positions.get(sid)
                if s_pos is None:
                    continue
                az = self._calc_azimuth(u['pos'], s_pos)
                beam_idx = int(az / (360.0 / max(1, int(self.ACTIVE_BEAMS)))) % max(1, int(self.ACTIVE_BEAMS))
                beam_id = f"{sid}_UserBeam_{beam_idx}"
                if not self.G.has_node(beam_id):
                    self.G.add_node(
                        beam_id,
                        type='user_beam',
                        capacity=beam_capacity,
                        capacity_hw=beam_capacity,
                        load=0.0,
                    )
                if not self.G.has_edge(beam_id, sid):
                    self.G.add_edge(beam_id, sid, capacity=beam_capacity, delay=0.0, load=0.0, type='internal')
                if not self.G.has_edge(u['id'], beam_id):
                    self.G.add_edge(
                        u['id'],
                        beam_id,
                        capacity=1000.0,
                        distance=dist,
                        delay=dist / 300000.0,
                        load=0.0,
                        type='access',
                    )

        if (
            _get_config("SNAPSHOT_STATS")
            and t_min not in self._snapshot_stats_written
        ):
            n_sat_total = len(sat_positions)
            n_sat_active_a = len(active_sats_pre)
            n_sat_active_b = len(active_sats)
            n_isl = sum(1 for _, _, d in self.G.edges(data=True) if d.get("type") == "isl")
            n_access = sum(1 for _, _, d in self.G.edges(data=True) if d.get("type") == "access")
            n_feeder = sum(1 for _, _, d in self.G.edges(data=True) if d.get("type") == "feeder_link")
            sat_nodes = [n for n, attr in self.G.nodes(data=True) if attr.get("type") == "sat"]
            if sat_nodes:
                isl_edges = [(u, v) for u, v, d in self.G.edges(data=True) if d.get("type") == "isl"]
                H = nx.Graph()
                H.add_nodes_from(sat_nodes)
                H.add_edges_from(isl_edges)
                try:
                    gc = len(max(nx.connected_components(H), key=len)) / len(sat_nodes)
                except ValueError:
                    gc = 0.0
            else:
                gc = 0.0

            stats_path = SNAPSHOT_STATS_CSV
            _append_csv(
                stats_path,
                [
                    "time_min",
                    "sat_total",
                    "sat_active_a",
                    "sat_active_b",
                    "isl_edges",
                    "access_edges",
                    "feeder_edges",
                    "gc_sat_isl",
                ],
                [t_min, n_sat_total, n_sat_active_a, n_sat_active_b, n_isl, n_access, n_feeder, gc],
            )
            self._snapshot_stats_written.add(t_min)


    def _calc_elevation(self, u_pos, s_pos):
        vec = s_pos - u_pos
        u_norm = u_pos / np.linalg.norm(u_pos)
        v_norm = vec / np.linalg.norm(vec)
        cos_theta = np.dot(u_norm, v_norm)
        return np.degrees(np.arcsin(np.clip(cos_theta, -1, 1)))


    def _calc_elevation_batch(self, u_pos, s_pos_arr):
                                                                    
        vec = s_pos_arr - u_pos
        u_norm = u_pos / np.linalg.norm(u_pos)
        denom = np.linalg.norm(vec, axis=1)
        denom[denom == 0] = 1.0
        v_norm = vec / denom[:, None]
        cos_theta = np.clip(v_norm @ u_norm, -1.0, 1.0)
        return np.degrees(np.arcsin(cos_theta))

    def _calc_azimuth(self, u_pos, s_pos):
                                                                                   
        def _xyz_to_ll(p):
            r = np.linalg.norm(p)
            if r == 0:
                return 0.0, 0.0
            lat = np.degrees(np.arcsin(p[2] / r))
            lon = np.degrees(np.arctan2(p[1], p[0]))
            return np.radians(lat), np.radians(lon)

        lat1, lon1 = _xyz_to_ll(s_pos)
        lat2, lon2 = _xyz_to_ll(u_pos)

        dlon = lon2 - lon1
        y = np.sin(dlon) * np.cos(lat2)
        x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
        bearing = np.degrees(np.arctan2(y, x))
        return (bearing + 360.0) % 360.0

    def _check_los(self, p1, p2):
                                                            
        R_EARTH = 6371.0
        u = p1
        v = p2 - p1
        v_sq = np.dot(v, v)
        if v_sq == 0:
            return True
        t = -np.dot(u, v) / v_sq
        t = max(0.0, min(1.0, t))
        closest_point = u + t * v
        min_dist = np.linalg.norm(closest_point)
        return min_dist >= R_EARTH

    def _generate_detailed_flows(self, count=500, demand_scale=100.0):
        if not self.users:
            return []

        if count is None:
            selected_users = list(self.users)
        elif count <= len(self.users):
            selected_users = random.sample(self.users, count)
        else:
            selected_users = random.choices(self.users, k=count)

        gateway_pos = {g['id']: g['pos'] for g in self.gateways}
        flows = []
        for user in selected_users:
            gw_id = user.get('gateway')
            if not gw_id:
                continue
            gw_pos = gateway_pos.get(gw_id)
            if gw_pos is None:
                continue
            dist_km = np.linalg.norm(user['pos'] - gw_pos)
            demand = demand_scale * user['pop'] / (dist_km ** 2 + 1.0)
            flows.append((user['id'], gw_id, demand))
        return flows


    def _get_temporal_factor(self, lon, t_min):
        utc_hour = (t_min / 60.0) % 24.0
        local_hour = (utc_hour + (lon / 15.0)) % 24.0
        diff = abs(local_hour - 21.0)
        diff = min(diff, 24.0 - diff)
        return 0.4 + 0.8 * np.exp(-(diff ** 2) / (2 * (2.5 ** 2)))

    def _generate_scaled_flows(self, flow_count=None, t_min=0):
        target_count = flow_count if flow_count is not None else NUM_FLOWS
        if not self.users:
            return []

        active_users = [
            u for u in self.users
            if u.get("adoption", 0.0) > 0 and u.get("gateway")
        ]
        if not active_users:
            return []

        weights = [u["adoption"] for u in active_users]
        if sum(weights) <= 0:
            return []

        sampled_srcs = random.choices(active_users, weights=weights, k=target_count)
        raw_flows = []

        all_gateway_ids = [g["id"] for g in self.gateways if g.get("id")]

        for u in sampled_srcs:
            src = u["id"]
            dst = u["gateway"]
            if all_gateway_ids:
                dst_choices = [gid for gid in all_gateway_ids if gid != dst]
                if dst_choices:
                    dst = random.choice(dst_choices)
                else:
                    dst = random.choice(all_gateway_ids)
            if src not in self.G or dst not in self.G:
                continue

            base_dem = 10.0 * u.get("pop_weight", 1.0)
            time_factor = self._get_temporal_factor(u.get("lon", 0.0), t_min)
            raw_flows.append((src, dst, base_dem * time_factor))

        if not raw_flows:
            print("Warning: No valid flows generated (connectivity issues?)")
            return []

        temp_g = self.G.copy()
        nx.set_edge_attributes(temp_g, 0.0, "load")
        total_hops = 0
        valid_cnt = 0

        hops_sample_size = int(FLOW_HOPS_SAMPLE_SIZE)
        if hops_sample_size <= 0 or hops_sample_size >= len(raw_flows):
            sample_subset = raw_flows
        else:
            sample_subset = raw_flows[:hops_sample_size]
        for u, v, _ in sample_subset:
            try:
                path = nx.shortest_path(temp_g, u, v)
                total_hops += len(path) - 1
                valid_cnt += 1
            except nx.NetworkXNoPath:
                pass

        avg_hops = max(1.0, total_hops / max(1, valid_cnt))
        effective_beams = set()
        for u, v, edge_attr in self.G.edges(data=True):
            if edge_attr.get("type") != "access":
                continue
            if self.G.nodes[u].get("type") == "user_beam":
                effective_beams.add(u)
            elif self.G.nodes[v].get("type") == "user_beam":
                effective_beams.add(v)

        raw_cap_sum = sum(
            self.G.nodes[beam].get("capacity", 0.0)
            for beam in effective_beams
        )
        k_factor = float(_get_config("USER_TOPK"))
        total_cap = raw_cap_sum / max(1.0, k_factor)
        target_ratio = TARGET_LOAD

        base_total = sum(d for _, _, d in raw_flows)
        if base_total <= 0 or total_cap <= 0:
            return []

        desired_total_load = total_cap * target_ratio
        global_scale = desired_total_load / (base_total * avg_hops)

        return [(u, v, d * global_scale) for u, v, d in raw_flows]

    def generate_gravity_traffic(self):
        flows = []
                    
        user_nodes = [u['id'] for u in self.users]
        if len(user_nodes) < 2: return {}
        
                          
        pairs = list(itertools.combinations(user_nodes, 2))
        selected_pairs = random.sample(pairs, min(len(pairs), 500))
        
        load_map = defaultdict(float)
        
        for u1_id, u2_id in selected_pairs:
                    
            p1 = next(u['pop'] for u in self.users if u['id'] == u1_id)
            p2 = next(u['pop'] for u in self.users if u['id'] == u2_id)
            
                   
            try:
                path = nx.shortest_path(self.G, u1_id, u2_id)
                demand = (p1 * p2) / (len(path)**2)          
                for node in path:
                    load_map[node] += demand
            except nx.NetworkXNoPath:
                pass
        return load_map

    def simulate_cascade(
        self,
        attack_dict,
        flows,
        capacity_factor=None,
        rerouting_delta=None,
        max_iter=20,
        attack_alpha=None,
        pre_failed_nodes=None,
        protected_nodes=None,
        protect_boost=1.0,
        return_details=False,
    ):
                                                                       
        if capacity_factor is None:
            capacity_factor = CAPACITY_FACTOR
        if rerouting_delta is None:
            rerouting_delta = REROUTING_DELTA

        G_curr = self.G.copy()
        failed_set = set()

        if pre_failed_nodes:
            pre_failed = [n for n in pre_failed_nodes if n in G_curr]
            if pre_failed:
                G_curr.remove_nodes_from(pre_failed)
                failed_set.update(pre_failed)

        for _, attr in G_curr.nodes(data=True):
            cap = attr.get("capacity", 0.0)
            attr["capacity"] = max(0.0, cap * capacity_factor)

        for _, _, attr in G_curr.edges(data=True):
            cap = attr.get("capacity", 0.0)
            attr["capacity"] = max(0.0, cap * capacity_factor)

        if protected_nodes and protect_boost > 1.0:
            for nid in protected_nodes:
                if nid in G_curr.nodes:
                    cap = G_curr.nodes[nid].get("capacity", 0.0)
                    G_curr.nodes[nid]["capacity"] = cap * protect_boost

        alpha = ATTACK_ALPHA if attack_alpha is None else attack_alpha
        for nid, q_i in attack_dict.items():
            if nid not in G_curr.nodes:
                continue
            cap = G_curr.nodes[nid].get("capacity", 0.0)
            degraded = max(0.0, cap * (1.0 - alpha * q_i))
            if degraded <= 0.0:
                G_curr.remove_node(nid)
                failed_set.add(nid)
            else:
                G_curr.nodes[nid]["capacity"] = degraded

        def edge_key(u, v):
            return (u, v) if u <= v else (v, u)

        def path_valid(path):
            if not path:
                return False
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                if u not in G_curr or v not in G_curr or not G_curr.has_edge(u, v):
                    return False
            return True

        edge_load_prev = {}
        flow_paths = {}
        total_demand = sum(demand for _, _, demand in flows) if flows else 0.0
        overload_node_events = 0
        overload_edge_events = 0
        unique_overloaded_nodes = set()
        unique_overloaded_edges = set()
        peak_node_utilization = 0.0
        peak_edge_utilization = 0.0
        final_delivered_demand = 0.0
        final_avg_delay = 0.0
        final_avg_hops = 0.0
        final_routed_flow_count = 0
        final_node_load_map = {}
        final_edge_load_map = {}
        iteration = 0
        while True:
            iteration += 1
            if len(G_curr) == 0:
                break

            delta = rerouting_delta
            for u, v, attr in G_curr.edges(data=True):
                prev_load = edge_load_prev.get(edge_key(u, v), 0.0)
                residual = attr.get("capacity", 0.0) - prev_load
                if residual <= 0:
                    weight = 1e9
                else:
                    weight = 1.0 / residual + delta * attr.get("delay", 0.01)
                attr["route_weight"] = weight

            edge_load_curr = defaultdict(float)
            node_load_curr = defaultdict(float)

            traffic_routed = False
            delivered_demand_curr = 0.0
            path_delay_sum_curr = 0.0
            path_hops_sum_curr = 0.0
            routed_flow_count_curr = 0
            for src, dst, demand in flows:
                if src not in G_curr or dst not in G_curr:
                    continue

                cache_key = (src, dst)
                path = flow_paths.get(cache_key)
                if path is None or not path_valid(path):
                    try:
                        path = nx.dijkstra_path(G_curr, src, dst, weight="route_weight")
                    except nx.NetworkXNoPath:
                        flow_paths.pop(cache_key, None)
                        continue
                    flow_paths[cache_key] = path

                traffic_routed = True
                delivered_demand_curr += demand
                routed_flow_count_curr += 1
                node_load_curr[src] += demand
                path_hops_sum_curr += max(0, len(path) - 1) * demand
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    edge_load_curr[edge_key(u, v)] += demand
                    if G_curr.has_edge(u, v):
                        path_delay_sum_curr += G_curr[u][v].get("delay", 0.01) * demand
                    node_load_curr[v] += demand

            if not traffic_routed:
                break

            final_delivered_demand = delivered_demand_curr
            final_routed_flow_count = routed_flow_count_curr
            if delivered_demand_curr > 0:
                final_avg_delay = path_delay_sum_curr / delivered_demand_curr
                final_avg_hops = path_hops_sum_curr / delivered_demand_curr
            else:
                final_avg_delay = 0.0
                final_avg_hops = 0.0
            final_node_load_map = dict(node_load_curr)
            final_edge_load_map = dict(edge_load_curr)

            nx.set_edge_attributes(G_curr, 0.0, "load")
            nx.set_node_attributes(G_curr, 0.0, "load")
            for (u, v), load in edge_load_curr.items():
                if G_curr.has_edge(u, v):
                    G_curr[u][v]["load"] = load
            for n, load in node_load_curr.items():
                if n in G_curr:
                    G_curr.nodes[n]["load"] = load

            failed_edges = []
            for u, v, attr in G_curr.edges(data=True):
                if attr.get("type") == "internal":
                    continue
                cap = float(attr.get("capacity", 0.0) or 0.0)
                load = float(attr.get("load", 0.0) or 0.0)
                if cap > 0:
                    peak_edge_utilization = max(peak_edge_utilization, load / cap)
                elif load > 0:
                    peak_edge_utilization = max(peak_edge_utilization, 1.0)
                if attr.get("load", 0.0) > attr.get("capacity", 0.0):
                    failed_edges.append((u, v))
                    unique_overloaded_edges.add(edge_key(u, v))
            overload_edge_events += len(failed_edges)
            if failed_edges:
                G_curr.remove_edges_from(failed_edges)

            newly_failed = set()
            for n, attr in G_curr.nodes(data=True):
                cap = float(attr.get("capacity", 0.0) or 0.0)
                load = float(attr.get("load", 0.0) or 0.0)
                if cap > 0:
                    peak_node_utilization = max(peak_node_utilization, load / cap)
                elif load > 0:
                    peak_node_utilization = max(peak_node_utilization, 1.0)
                if attr.get("load", 0.0) > attr.get("capacity", 0.0):
                    newly_failed.add(n)
                    unique_overloaded_nodes.add(n)
            overload_node_events += len(newly_failed)

            if not newly_failed and not failed_edges:
                break

            if newly_failed:
                edges_to_remove = []
                for n in newly_failed:
                    edges_to_remove.extend(list(G_curr.edges(n)))
                G_curr.remove_edges_from(edges_to_remove)
                G_curr.remove_nodes_from(newly_failed)
                failed_set.update(newly_failed)
            edge_load_prev = edge_load_curr

            if iteration >= max_iter:
                break

        if return_details:
            delivered_ratio = (final_delivered_demand / total_demand) if total_demand > 0 else 0.0
            return {
                "failed_set": failed_set,
                "graph": G_curr,
                "iterations": iteration,
                "overload_node_events": overload_node_events,
                "overload_edge_events": overload_edge_events,
                "unique_overloaded_node_count": len(unique_overloaded_nodes),
                "unique_overloaded_edge_count": len(unique_overloaded_edges),
                "peak_node_utilization": peak_node_utilization,
                "peak_edge_utilization": peak_edge_utilization,
                "delivered_demand": final_delivered_demand,
                "delivered_ratio": delivered_ratio,
                "avg_delay": final_avg_delay,
                "avg_hops": final_avg_hops,
                "routed_flow_count": final_routed_flow_count,
                "total_demand": total_demand,
                "node_load_map": final_node_load_map,
                "edge_load_map": final_edge_load_map,
            }
        return failed_set

    def evaluate_network_performance(self, G_sub, bg_flows, probe_flows, bg_sample=800, attack_dict=None, attack_alpha=None):
        if len(G_sub) < 2 or not bg_flows or not probe_flows:
            return 0.0

        def edge_key(u, v):
            return (u, v) if u <= v else (v, u)

        residual = {}
        for u, v, attr in G_sub.edges(data=True):
            residual[edge_key(u, v)] = attr.get("capacity", 0.0)

        node_residual = {n: attr.get("capacity", 0.0) for n, attr in G_sub.nodes(data=True)}
        if attack_dict:
            alpha = ATTACK_ALPHA if attack_alpha is None else attack_alpha
            for nid, q_i in attack_dict.items():
                if nid not in node_residual:
                    continue
                degraded = node_residual[nid] * (1.0 - alpha * q_i)
                node_residual[nid] = max(0.0, degraded)

        delta = REROUTING_DELTA

        def path_has_capacity(path, demand):
            for node in path:
                if node_residual.get(node, 0.0) < demand:
                    return False
            return True

        def consume_path(path, demand):
            for i in range(len(path) - 1):
                key = edge_key(path[i], path[i + 1])
                residual[key] -= demand
            for node in path:
                node_residual[node] -= demand

        def route_and_consume(flow_list):
            consumed = 0
            for src, dst, demand in flow_list:
                if src not in G_sub or dst not in G_sub:
                    continue

                def weight(u, v, d):
                    key = edge_key(u, v)
                    res = residual.get(key, 0.0)
                    if res <= 0:
                        return 1e9
                    return 1.0 / res + delta * d.get("delay", 0.01)

                try:
                    path = nx.dijkstra_path(G_sub, src, dst, weight=weight)
                except nx.NetworkXNoPath:
                    continue

                feasible = True
                for i in range(len(path) - 1):
                    key = edge_key(path[i], path[i + 1])
                    if residual.get(key, 0.0) < demand:
                        feasible = False
                        break

                if feasible and not path_has_capacity(path, demand):
                    feasible = False

                if not feasible:
                    continue

                consumed += demand
                consume_path(path, demand)
            return consumed

        bg_pool = list(bg_flows)
        random.shuffle(bg_pool)
        route_and_consume(bg_pool[: min(len(bg_pool), bg_sample)])

        total_probe = 0.0
        delivered_probe = 0.0
        for src, dst, demand in probe_flows:
            total_probe += demand
            if src not in G_sub or dst not in G_sub:
                continue

            def weight(u, v, d):
                key = edge_key(u, v)
                res = residual.get(key, 0.0)
                if res <= 0:
                    return 1e9
                return 1.0 / res + delta * d.get("delay", 0.01)

            try:
                path = nx.dijkstra_path(G_sub, src, dst, weight=weight)
            except nx.NetworkXNoPath:
                continue

            feasible = True
            for i in range(len(path) - 1):
                key = edge_key(path[i], path[i + 1])
                if residual.get(key, 0.0) < demand:
                    feasible = False
                    break

            if feasible and not path_has_capacity(path, demand):
                feasible = False

            if not feasible:
                continue

            delivered_probe += demand
            consume_path(path, demand)

        if total_probe <= 0:
            return 0.0
        return delivered_probe / total_probe

    def run_hbc_calculation_analysis(self):
        print("Running HBC calculation...")

        time_steps = _get_config("TIME_TICKS")
        sample_count = _get_config("HBC_CALCULATION_TIME_SAMPLES")
        if len(time_steps) <= sample_count:
            sample_steps = list(time_steps)
        else:
            idxs = np.linspace(0, len(time_steps) - 1, sample_count, dtype=int)
            sample_steps = [time_steps[i] for i in idxs]

        base_time = sample_steps[0] if sample_steps else 0
        self.build_snapshot(base_time)

        all_nodes = sorted(self.G.nodes())
        node_ids = self._filter_nodes_by_types(all_nodes, SGB_TYPES)
        data = {
            "id": [],
            "deg": [],
            "bet": [],
            "clo": [],
            "pr": [],
            "hbc": [],
        }
        self.pre_failure_hbc_rows = []
        self.pre_failure_hbc_aggregate = {}
        self.service_dependency_hyperedge_rows = []
        self.user_split_rows = []
        self.hbc_hypergraph_diagnostics = []
        if not node_ids:
            return data

        deg_sum = {n: 0.0 for n in node_ids}
        bet_sum = {n: 0.0 for n in node_ids}
        clo_sum = {n: 0.0 for n in node_ids}
        pr_sum = {n: 0.0 for n in node_ids}

        self.hbc_calculation_cache = {
            "sample_steps": list(sample_steps),
            "time_steps": {},
            "hbc_user_scope": _get_hbc_user_scope(),
            "constellation_setting": _get_constellation_setting(),
            "hbc_betas": _get_hbc_betas(),
        }

        total_steps = len(sample_steps)
        progress_total = total_steps
        _progress_bar("HBC calculation", 0, progress_total)
        pre_failure_values = {
            "exposure": defaultdict(list),
            "fragility": defaultdict(list),
            "load_pressure": defaultdict(list),
            "hbc_t": defaultdict(list),
        }

        for t_idx, t in enumerate(sample_steps, start=1):
            self.build_snapshot(t)

            G_full = self.G
            node_ids_t = self._filter_nodes_by_types(list(G_full.nodes()), SGB_TYPES)
            deg_map_t = dict(G_full.degree())
            bet_map_t = nx.betweenness_centrality(G_full)
            clo_map_t = nx.closeness_centrality(G_full)
            pr_map_t = nx.pagerank(G_full, alpha=0.85)
            pre_failure_hbc_t = self._compute_pre_failure_hbc_for_snapshot(G_full, t)
            self.pre_failure_hbc_rows.extend(pre_failure_hbc_t["rows"])
            self.service_dependency_hyperedge_rows.extend(
                pre_failure_hbc_t.get("hyperedge_rows", [])
            )
            self.user_split_rows.extend(pre_failure_hbc_t.get("user_split_rows", []))
            self.hbc_hypergraph_diagnostics.append(
                pre_failure_hbc_t.get("diagnostics", {"time_min": t})
            )
            for field in pre_failure_values:
                for node, value in pre_failure_hbc_t[field].items():
                    pre_failure_values[field][node].append(float(value))

            for node in node_ids:
                if node in node_ids_t:
                    deg_sum[node] += deg_map_t.get(node, 0.0)
                    bet_sum[node] += bet_map_t.get(node, 0.0)
                    clo_sum[node] += clo_map_t.get(node, 0.0)
                    pr_sum[node] += pr_map_t.get(node, 0.0)

            hbc_map_t = dict(pre_failure_hbc_t["hbc_t"])

            sorted_deg_t = sorted(node_ids_t, key=lambda n: deg_map_t.get(n, 0.0), reverse=True)
            sorted_bet_t = sorted(node_ids_t, key=lambda n: bet_map_t.get(n, 0.0), reverse=True)
            sorted_clo_t = sorted(node_ids_t, key=lambda n: clo_map_t.get(n, 0.0), reverse=True)
            sorted_pr_t = sorted(node_ids_t, key=lambda n: pr_map_t.get(n, 0.0), reverse=True)
            sorted_hbc_t = sorted(node_ids_t, key=lambda n: hbc_map_t.get(n, 0.0), reverse=True)

            self.hbc_calculation_cache["time_steps"][t] = {
                "node_ids": node_ids_t,
                "deg_map": deg_map_t,
                "bet_map": bet_map_t,
                "clo_map": clo_map_t,
                "pr_map": pr_map_t,
                "sorted_deg": sorted_deg_t,
                "sorted_bet": sorted_bet_t,
                "sorted_clo": sorted_clo_t,
                "sorted_pr": sorted_pr_t,
                "sorted_hbc": sorted_hbc_t,
                "hbc_map": hbc_map_t,
                "pre_failure_hbc_map_t": hbc_map_t,
            }
            _progress_bar("HBC calculation", t_idx, progress_total)

        steps = max(1, len(sample_steps))
        deg_map = {n: deg_sum[n] / steps for n in node_ids}
        bet_map = {n: bet_sum[n] / steps for n in node_ids}
        clo_map = {n: clo_sum[n] / steps for n in node_ids}
        pr_map = {n: pr_sum[n] / steps for n in node_ids}
        pre_failure_aggregate = {}
        all_pre_failure_nodes = set()
        for field_values in pre_failure_values.values():
            all_pre_failure_nodes.update(field_values.keys())
        for node in all_pre_failure_nodes:
            hbc_values = pre_failure_values["hbc_t"].get(node, [])
            pre_failure_aggregate[node] = {
                "exposure_mean": float(np.mean(pre_failure_values["exposure"].get(node, [0.0]))),
                "fragility_mean": float(np.mean(pre_failure_values["fragility"].get(node, [0.0]))),
                "load_pressure_mean": float(np.mean(pre_failure_values["load_pressure"].get(node, [0.0]))),
                "hbc_mean": float(np.mean(hbc_values)) if hbc_values else 0.0,
                "hbc_peak": float(np.max(hbc_values)) if hbc_values else 0.0,
            }
        self.pre_failure_hbc_aggregate = pre_failure_aggregate

        # Attack ranking uses the HBC computed for the matching snapshot.
        for cache_t in self.hbc_calculation_cache["time_steps"].values():
            current_nodes = cache_t.get("node_ids", [])
            snapshot_hbc_map = {
                node: cache_t.get("pre_failure_hbc_map_t", {}).get(node, 0.0)
                for node in current_nodes
            }
            cache_t["hbc_map"] = snapshot_hbc_map
            cache_t["sorted_hbc"] = sorted(
                current_nodes,
                key=lambda n: snapshot_hbc_map.get(n, 0.0),
                reverse=True,
            )

        for node in node_ids:
            deg = deg_map.get(node, 0)
            hbc = pre_failure_aggregate.get(node, {}).get("hbc_mean", 0.0)

            data["id"].append(node)
            data["deg"].append(deg)
            data["bet"].append(bet_map.get(node, 0.0))
            data["clo"].append(clo_map.get(node, 0.0))
            data["pr"].append(pr_map.get(node, 0.0))
            data["hbc"].append(hbc)

        _progress_bar("HBC calculation", progress_total, progress_total, done=True)
        return data

    def run_attack_simulation_comparison(self, attack_alpha=None, attack_simulation_cache=None):
                                                           
        alpha_note = ATTACK_ALPHA if attack_alpha is None else attack_alpha
        hbc_user_scope = _get_hbc_user_scope()
        constellation_setting = _get_constellation_setting()
        hbc_betas = _get_hbc_betas()

        hbc_calculation_cache = getattr(self, "hbc_calculation_cache", None)
        if hbc_calculation_cache and hbc_calculation_cache.get("time_steps"):
            cached_scope = hbc_calculation_cache.get("hbc_user_scope")
            if cached_scope != hbc_user_scope:
                raise RuntimeError(
                    "HBC cache rejected: expected "
                    f"hbc_user_scope={hbc_user_scope}, found "
                    f"{cached_scope or '<empty>'}"
                )
            cached_setting = _normalize_constellation_setting(
                hbc_calculation_cache.get("constellation_setting", "")
            )
            if cached_setting != constellation_setting:
                raise RuntimeError(
                    "HBC cache rejected: expected "
                    f"setting={constellation_setting}, found "
                    f"{cached_setting or '<empty>'}"
                )
            cached_betas = hbc_calculation_cache.get("hbc_betas", HBC_BETA_DEFAULTS)
            if tuple(cached_betas) != tuple(hbc_betas):
                raise RuntimeError(
                    "HBC cache rejected: expected "
                    f"hbc_beta={hbc_betas}, found {tuple(cached_betas)}"
                )
        if attack_simulation_cache and attack_simulation_cache.get("time_steps"):
            cached_scope = attack_simulation_cache.get("hbc_user_scope")
            if cached_scope != hbc_user_scope:
                raise RuntimeError(
                    "HBC cache rejected: expected "
                    f"hbc_user_scope={hbc_user_scope}, found "
                    f"{cached_scope or '<empty>'}"
                )
            cached_setting = _normalize_constellation_setting(
                attack_simulation_cache.get("constellation_setting", "")
            )
            if cached_setting != constellation_setting:
                raise RuntimeError(
                    "HBC cache rejected: expected "
                    f"setting={constellation_setting}, found "
                    f"{cached_setting or '<empty>'}"
                )
            cached_betas = attack_simulation_cache.get("hbc_betas", HBC_BETA_DEFAULTS)
            if tuple(cached_betas) != tuple(hbc_betas):
                raise RuntimeError(
                    "HBC cache rejected: expected "
                    f"hbc_beta={hbc_betas}, found {tuple(cached_betas)}"
                )
        use_hbc_cache = False
        use_csv_cache = False
        cache_steps = []
        if attack_simulation_cache is None and hbc_calculation_cache and hbc_calculation_cache.get("time_steps"):
            use_hbc_cache = True
            cache_steps = list(hbc_calculation_cache.get("sample_steps") or hbc_calculation_cache["time_steps"].keys())
        elif attack_simulation_cache and attack_simulation_cache.get("time_steps"):
            use_csv_cache = True
            cache_steps = list(attack_simulation_cache.get("sample_steps") or attack_simulation_cache["time_steps"].keys())

        if cache_steps:
            cache_steps = sorted(cache_steps)
            if len(cache_steps) > 5:
                idxs = [
                    0,
                    len(cache_steps) // 4,
                    len(cache_steps) // 2,
                    (3 * len(cache_steps)) // 4,
                    len(cache_steps) - 1,
                ]
                cache_steps = [cache_steps[i] for i in idxs]

        if not use_hbc_cache and not use_csv_cache and not attack_simulation_cache:
            return np.array([]), {}, []

        frac_step = float(_get_config("ATTACK_SIMULATION_FRACTION_STEP"))
        frac_max = float(_get_config("ATTACK_SIMULATION_FRACTION_MAX"))
        fractions = np.r_[np.arange(0, frac_max, frac_step), frac_max]
        if attack_simulation_cache:
            fractions = attack_simulation_cache.get("fractions", fractions)

        attack_severity = ATTACK_SEVERITY
        attack_flow_count = ATTACK_SIMULATION_ATTACK_FLOW_COUNT
        attack_runs = max(1, int(_get_config("ATTACK_SIMULATION_RUNS")))
        per_time_results = []
        scenario_specs = [("SGB", SGB_TYPES)]
        ranker_prefixes = ["deg", "bet", "clo", "pr", "hbc"]
        user_impact_fields = [
            "uir",
            "wuir",
            "baseline_connected_users",
            "baseline_total_users",
            "baseline_connectivity_ratio",
            "baseline_connected_weight",
            "disconnected_users",
            "disconnected_weight",
        ]

        def empty_series():
            return [0.0 for _ in fractions]

        def init_result():
            result = {
                "deg_service_cir": empty_series(),
                "bet_service_cir": empty_series(),
                "clo_service_cir": empty_series(),
                "pr_service_cir": empty_series(),
                "hbc_service_cir": empty_series(),
            }
            for prefix in ranker_prefixes:
                for field in user_impact_fields:
                    result[f"{prefix}_{field}"] = empty_series()
            return result

        def mean_series(series_list):
            if not series_list:
                return empty_series()
            arr = np.array(series_list, dtype=float)
            return list(np.mean(arr, axis=0))

        def mean_result_dict(results_list):
            if not results_list:
                return {label: init_result() for label, _ in scenario_specs}
            out = {}
            for label, _ in scenario_specs:
                out[label] = {}
                for key in init_result().keys():
                    series_list = [res[label][key] for res in results_list if res and label in res]
                    out[label][key] = mean_series(series_list)
            return out

        def compute_for_snapshot(node_ids, sorted_deg, sorted_bet, sorted_clo, sorted_pr, sorted_hbc, base_flows):
            if not base_flows:
                return {label: init_result() for label, _ in scenario_specs}

            baseline_details = self.simulate_cascade(
                attack_dict={},
                flows=base_flows,
                attack_alpha=attack_alpha,
                return_details=True,
            )
            baseline_service = float(baseline_details.get("delivered_ratio", 0.0) or 0.0)
            baseline_graph = baseline_details.get("graph")
            baseline_connected_all = self._connected_users_to_gateways(baseline_graph)
            (
                baseline_connected_users,
                evaluation_user_ids,
                baseline_total_users,
            ) = self._select_evaluation_user_cohort(
                baseline_graph,
                baseline_connected_all,
            )
            user_weight_map = self._build_user_weight_map()
            results = {}

            for label, type_set in scenario_specs:
                candidate_nodes = self._filter_nodes_by_types(node_ids, type_set)
                if not candidate_nodes:
                    results[label] = init_result()
                    continue

                candidate_set = set(candidate_nodes)
                s_deg = [n for n in sorted_deg if n in candidate_set]
                s_bet = [n for n in sorted_bet if n in candidate_set]
                s_clo = [n for n in sorted_clo if n in candidate_set]
                s_pr = [n for n in sorted_pr if n in candidate_set]
                s_hbc = [n for n in sorted_hbc if n in candidate_set]

                res_deg_service_cir = []
                res_bet_service_cir = []
                res_clo_service_cir = []
                res_pr_service_cir = []
                res_hbc_service_cir = []
                impact_series = {
                    prefix: {field: [] for field in user_impact_fields}
                    for prefix in ranker_prefixes
                }
                failed_deg = set()
                failed_bet = set()
                failed_clo = set()
                failed_pr = set()
                failed_hbc = set()

                def append_user_impact(prefix, details):
                    attack_graph = details.get("graph") if isinstance(details, dict) else None
                    attack_connected_users = (
                        self._connected_users_to_gateways(attack_graph)
                        & evaluation_user_ids
                    )
                    impact = self._compute_user_impact_metrics(
                        baseline_connected_users,
                        attack_connected_users,
                        user_weight_map,
                        baseline_total_users=baseline_total_users,
                    )
                    impact_series[prefix]["uir"].append(float(impact["uir"]))
                    impact_series[prefix]["wuir"].append(float(impact["wuir"]))
                    impact_series[prefix]["baseline_connected_users"].append(
                        float(impact["baseline_connected_users_count"])
                    )
                    impact_series[prefix]["baseline_total_users"].append(
                        float(impact["baseline_total_users"])
                    )
                    impact_series[prefix]["baseline_connectivity_ratio"].append(
                        float(impact["baseline_connectivity_ratio"])
                    )
                    impact_series[prefix]["baseline_connected_weight"].append(
                        float(impact["baseline_connected_weight"])
                    )
                    impact_series[prefix]["disconnected_users"].append(
                        float(impact["disconnected_users"])
                    )
                    impact_series[prefix]["disconnected_weight"].append(
                        float(impact["disconnected_weight"])
                    )

                for f in fractions:
                    num = int(len(candidate_nodes) * f)

                    targets_d = s_deg[:num]
                    attack_dict_d = {t: attack_severity for t in targets_d}
                    details_d = self.simulate_cascade(
                        attack_dict_d,
                        base_flows,
                        attack_alpha=attack_alpha,
                        pre_failed_nodes=failed_deg,
                        return_details=True,
                    )
                    failed_deg = set(details_d.get("failed_set", set()))
                    service_deg = float(details_d.get("delivered_ratio", 0.0) or 0.0)
                    if baseline_service > 0:
                        res_deg_service_cir.append(max(0.0, baseline_service - service_deg) / baseline_service)
                    else:
                        res_deg_service_cir.append(0.0)
                    append_user_impact("deg", details_d)
                    targets_bt = s_bet[:num]
                    attack_dict_bt = {t: attack_severity for t in targets_bt}
                    details_bt = self.simulate_cascade(
                        attack_dict_bt,
                        base_flows,
                        attack_alpha=attack_alpha,
                        pre_failed_nodes=failed_bet,
                        return_details=True,
                    )
                    failed_bet = set(details_bt.get("failed_set", set()))
                    service_bt = float(details_bt.get("delivered_ratio", 0.0) or 0.0)
                    if baseline_service > 0:
                        res_bet_service_cir.append(max(0.0, baseline_service - service_bt) / baseline_service)
                    else:
                        res_bet_service_cir.append(0.0)
                    append_user_impact("bet", details_bt)
                    targets_cl = s_clo[:num]
                    attack_dict_cl = {t: attack_severity for t in targets_cl}
                    details_cl = self.simulate_cascade(
                        attack_dict_cl,
                        base_flows,
                        attack_alpha=attack_alpha,
                        pre_failed_nodes=failed_clo,
                        return_details=True,
                    )
                    failed_clo = set(details_cl.get("failed_set", set()))
                    service_cl = float(details_cl.get("delivered_ratio", 0.0) or 0.0)
                    if baseline_service > 0:
                        res_clo_service_cir.append(max(0.0, baseline_service - service_cl) / baseline_service)
                    else:
                        res_clo_service_cir.append(0.0)
                    append_user_impact("clo", details_cl)
                    targets_pr = s_pr[:num]
                    attack_dict_pr = {t: attack_severity for t in targets_pr}
                    details_pr = self.simulate_cascade(
                        attack_dict_pr,
                        base_flows,
                        attack_alpha=attack_alpha,
                        pre_failed_nodes=failed_pr,
                        return_details=True,
                    )
                    failed_pr = set(details_pr.get("failed_set", set()))
                    service_pr = float(details_pr.get("delivered_ratio", 0.0) or 0.0)
                    if baseline_service > 0:
                        res_pr_service_cir.append(max(0.0, baseline_service - service_pr) / baseline_service)
                    else:
                        res_pr_service_cir.append(0.0)
                    append_user_impact("pr", details_pr)
                    targets_b = s_hbc[:num]
                    attack_dict_b = {t: attack_severity for t in targets_b}
                    details_b = self.simulate_cascade(
                        attack_dict_b,
                        base_flows,
                        attack_alpha=attack_alpha,
                        pre_failed_nodes=failed_hbc,
                        return_details=True,
                    )
                    failed_hbc = set(details_b.get("failed_set", set()))
                    service_b = float(details_b.get("delivered_ratio", 0.0) or 0.0)
                    if baseline_service > 0:
                        res_hbc_service_cir.append(max(0.0, baseline_service - service_b) / baseline_service)
                    else:
                        res_hbc_service_cir.append(0.0)
                    append_user_impact("hbc", details_b)
                result = {
                    "deg_service_cir": res_deg_service_cir,
                    "bet_service_cir": res_bet_service_cir,
                    "clo_service_cir": res_clo_service_cir,
                    "pr_service_cir": res_pr_service_cir,
                    "hbc_service_cir": res_hbc_service_cir,
                }
                for prefix, field_map in impact_series.items():
                    for field, values in field_map.items():
                        result[f"{prefix}_{field}"] = values
                results[label] = result
            return results

        scenario_accum = {
            label: {key: [] for key in init_result().keys()}
            for label, _ in scenario_specs
        }

        if use_hbc_cache or use_csv_cache:
            for t in cache_steps:
                results_runs = []
                for _ in range(attack_runs):
                    if use_hbc_cache:
                        cache_t = hbc_calculation_cache["time_steps"].get(t)
                        if not cache_t:
                            continue

                        self.build_snapshot(t)
                        node_ids = cache_t.get("node_ids", [])
                        node_ids = self._filter_nodes_by_types(node_ids, SGB_TYPES)
                        if not node_ids:
                            continue

                        sorted_deg = cache_t.get("sorted_deg", [])
                        sorted_bet = cache_t.get("sorted_bet", [])
                        sorted_clo = cache_t.get("sorted_clo", [])
                        sorted_pr = cache_t.get("sorted_pr", [])
                        sorted_hbc = cache_t.get("sorted_hbc")
                        if sorted_hbc is None:
                            hbc_map = cache_t.get("hbc_map", {})
                            if not hbc_map:
                                continue
                            sorted_hbc = sorted(node_ids, key=lambda n: hbc_map.get(n, 0.0), reverse=True)
                        if not sorted_hbc:
                            continue

                        base_flows = cache_t.get("flows") or []
                        test_flows = self._generate_scaled_flows(flow_count=attack_flow_count, t_min=t)
                        if not test_flows:
                            test_flows = list(base_flows)
                        base_flows = test_flows
                    else:
                        cache_t = attack_simulation_cache["time_steps"].get(t)
                        if not cache_t:
                            continue

                        self.build_snapshot(t)
                        node_ids = cache_t.get("node_ids") or list(self.G.nodes())
                        node_ids = [n for n in node_ids if n in self.G]
                        node_ids = self._filter_nodes_by_types(node_ids, SGB_TYPES)
                        if not node_ids:
                            continue

                        deg_map = cache_t.get("deg_map", {})
                        bet_map = cache_t.get("bet_map", {})
                        clo_map = cache_t.get("clo_map", {})
                        pr_map = cache_t.get("pr_map", {})
                        hbc_map = cache_t.get("hbc_map", {}) or {}

                        sorted_deg = sorted(node_ids, key=lambda n: deg_map.get(n, 0.0), reverse=True)
                        sorted_bet = sorted(node_ids, key=lambda n: bet_map.get(n, 0.0), reverse=True)
                        sorted_clo = sorted(node_ids, key=lambda n: clo_map.get(n, 0.0), reverse=True)
                        sorted_pr = sorted(node_ids, key=lambda n: pr_map.get(n, 0.0), reverse=True)
                        sorted_hbc = cache_t.get("sorted_hbc")
                        if sorted_hbc is None:
                            if not hbc_map:
                                continue
                            sorted_hbc = sorted(node_ids, key=lambda n: hbc_map.get(n, 0.0), reverse=True)
                        if not sorted_hbc:
                            continue

                        test_flows = self._generate_scaled_flows(flow_count=attack_flow_count, t_min=t)
                        if not test_flows:
                            test_flows = list(cache_t.get("flows") or [])
                        base_flows = test_flows

                    results_t = compute_for_snapshot(
                        node_ids,
                        sorted_deg,
                        sorted_bet,
                        sorted_clo,
                        sorted_pr,
                        sorted_hbc,
                        base_flows,
                    )
                    results_runs.append(results_t)

                results_t = mean_result_dict(results_runs)
                per_time_results.append({"time": t, "scenarios": results_t})
                for label, _ in scenario_specs:
                    for key in scenario_accum[label].keys():
                        scenario_accum[label][key].append(results_t[label][key])
        else:
            node_ids = attack_simulation_cache["node_ids"]
            node_ids = self._filter_nodes_by_types(node_ids, SGB_TYPES)
            return np.array([]), {}, []

        scenario_results = {}
        for label, _ in scenario_specs:
            scenario_results[label] = {
                key: mean_series(series_list)
                for key, series_list in scenario_accum[label].items()
            }

        return fractions, scenario_results, per_time_results


def _progress_bar(label, current, total, width=30, done=False):
    total = max(1, int(total))
    current = max(0, min(int(current), total))
    filled = int(width * current / total)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r{label} [{bar}] {current}/{total}", end="", flush=True)
    if done:
        print()


def _resolve_out_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    if os.path.dirname(path):
        return _resolve_project_path(path)
    out_dir = OUTPUT_DIR
    if not out_dir:
        return _resolve_project_path(path)
    out_dir = _resolve_project_path(out_dir)
    return os.path.join(out_dir, path)

def _write_csv(path, header, rows):
    path = _resolve_out_path(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def _append_csv(path, header, row):
    path = _resolve_out_path(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerow(row)

def _write_hbc_results(sim):
    data = sim.run_hbc_calculation_analysis()
    beta1, beta2, beta3 = _get_hbc_betas()
    cache = getattr(sim, "hbc_calculation_cache", None)
    aggregate = getattr(sim, "pre_failure_hbc_aggregate", {}) or {}
    node_type_map = {
        row.get("node"): row.get("type", "")
        for row in (getattr(sim, "pre_failure_hbc_rows", []) or [])
    }

    rows = []
    if cache and cache.get("time_steps"):
        for time_min in cache.get("sample_steps", cache["time_steps"].keys()):
            snapshot = cache["time_steps"].get(time_min)
            if not snapshot:
                continue
            for node_id in snapshot.get("node_ids", []):
                node_aggregate = aggregate.get(node_id, {})
                rows.append(
                    [
                        time_min,
                        node_id,
                        node_type_map.get(node_id, ""),
                        snapshot.get("deg_map", {}).get(node_id, 0.0),
                        snapshot.get("bet_map", {}).get(node_id, 0.0),
                        snapshot.get("clo_map", {}).get(node_id, 0.0),
                        snapshot.get("pr_map", {}).get(node_id, 0.0),
                        node_aggregate.get("hbc_mean", 0.0),
                        snapshot.get("hbc_map", {}).get(node_id, 0.0),
                        node_aggregate.get("exposure_mean", 0.0),
                        node_aggregate.get("fragility_mean", 0.0),
                        node_aggregate.get("load_pressure_mean", 0.0),
                        node_aggregate.get("hbc_peak", 0.0),
                        beta1,
                        beta2,
                        beta3,
                        HBC_DEFINITION,
                    ]
                )
    else:
        for idx, node_id in enumerate(data.get("id", [])):
            node_aggregate = aggregate.get(node_id, {})
            rows.append(
                [
                    0,
                    node_id,
                    node_type_map.get(node_id, ""),
                    data["deg"][idx],
                    data["bet"][idx],
                    data["clo"][idx],
                    data["pr"][idx],
                    data["hbc"][idx],
                    data["hbc"][idx],
                    node_aggregate.get("exposure_mean", 0.0),
                    node_aggregate.get("fragility_mean", 0.0),
                    node_aggregate.get("load_pressure_mean", 0.0),
                    node_aggregate.get("hbc_peak", 0.0),
                    beta1,
                    beta2,
                    beta3,
                    HBC_DEFINITION,
                ]
            )

    _write_csv(
        "Leo_HBC_Calculation.csv",
        [
            "time_min",
            "node_id",
            "node_type",
            "degree",
            "betweenness",
            "closeness",
            "pagerank",
            "hbc_mean",
            "hbc_t",
            "he_mean",
            "hf_mean",
            "hlp_mean",
            "hbc_peak",
            "beta1",
            "beta2",
            "beta3",
            "hbc_definition",
        ],
        rows,
    )

    by_snapshot_rows = []
    for row in getattr(sim, "pre_failure_hbc_rows", []) or []:
        by_snapshot_rows.append(
            [
                row.get("time_min", 0),
                row.get("node", ""),
                row.get("type", ""),
                row.get("physical_degree", 0.0),
                row.get("exposure", 0.0),
                row.get("exposure_norm", 0.0),
                row.get("fragility", 0.0),
                row.get("load_pressure", 0.0),
                row.get("load_pressure_norm", 0.0),
                row.get("hbc_t", 0.0),
            ]
        )
    _write_csv(
        "Leo_HBC_BySnapshot.csv",
        [
            "time_min",
            "node_id",
            "node_type",
            "physical_degree",
            "he",
            "he_normalized",
            "hf",
            "hlp",
            "hlp_normalized",
            "hbc_t",
        ],
        by_snapshot_rows,
    )

    hyperedge_fields = [
        "time_min",
        "user_id",
        "hyperedge_id",
        "path_rank",
        "paths_scanned",
        "pool_truncated",
        "stop_reason",
        "candidate_count",
        "selected_count",
        "path_cost",
        "shortest_cost",
        "q",
        "user_weight",
        "edge_weight",
        "gateway_id",
        "max_overlap_to_selected",
        "overlap_without_gateway",
        "nodes",
        "sgb_nodes",
    ]
    _write_csv(
        "Leo_ServiceDependency_Hyperedges.csv",
        hyperedge_fields,
        [
            [row.get(field, "") for field in hyperedge_fields]
            for row in (getattr(sim, "service_dependency_hyperedge_rows", []) or [])
        ],
    )


def _append_attack_rows(rows, fractions, time_label, panel_results, value_suffix):
    method_specs = [
        ("Degree", "deg"),
        ("Betweenness", "bet"),
        ("Closeness", "clo"),
        ("PageRank", "pr"),
        ("HBC", "hbc"),
    ]
    panel = panel_results.get("SGB", {})
    for index, fraction in enumerate(fractions):
        for method, prefix in method_specs:
            values = panel.get(f"{prefix}_{value_suffix}", [])
            value = values[index] if index < len(values) else 0.0
            rows.append([time_label, fraction, method, value])


def _get_failure_model_settings():
    cir_ratios = [
        float(value)
        for value in _get_config("CIR_CAPACITY_DEGRADATION_RATIOS")
    ]
    expected_cir_ratios = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    if cir_ratios != expected_cir_ratios:
        raise ValueError(
            "CIR_CAPACITY_DEGRADATION_RATIOS must be exactly "
            f"{expected_cir_ratios}; got {cir_ratios}"
        )

    uir_ratio = float(_get_config("UIR_HARD_OUTAGE_RATIO"))
    if uir_ratio != 1.0:
        raise ValueError(
            "UIR_HARD_OUTAGE_RATIO must be exactly 1.0 for hard outage; "
            f"got {uir_ratio}"
        )
    return cir_ratios, uir_ratio


def _run_failure_setting(sim, failure_ratio):
    fractions, averaged, by_time = sim.run_attack_simulation_comparison(
        attack_alpha=failure_ratio,
    )
    if len(fractions) == 0 or not averaged:
        return None
    return fractions, averaged, by_time


def _write_attack_results(sim):
    cir_rows = []
    uir_rows = []
    cir_ratios, uir_ratio = _get_failure_model_settings()
    cache = getattr(sim, "hbc_calculation_cache", None)
    if not cache or not cache.get("time_steps"):
        raise RuntimeError("Attack evaluation requires an in-memory HBC calculation.")

    total_settings = len(cir_ratios) + 1
    completed_settings = 0
    print("Running CIR capacity-degradation evaluation (0.4-0.9)...")
    _progress_bar("Failure evaluation", 0, total_settings)
    for ratio in cir_ratios:
        result = _run_failure_setting(sim, ratio)
        completed_settings += 1
        if result is None:
            _progress_bar(
                "Failure evaluation",
                completed_settings,
                total_settings,
            )
            continue
        fractions, averaged, by_time = result
        for snapshot in by_time:
            time_label = snapshot.get("time")
            panel_results = snapshot.get("scenarios", {})
            staged = []
            _append_attack_rows(
                staged,
                fractions,
                time_label,
                panel_results,
                "service_cir",
            )
            cir_rows.extend([[ratio, *row] for row in staged])
        staged = []
        _append_attack_rows(staged, fractions, "avg", averaged, "service_cir")
        cir_rows.extend([[ratio, *row] for row in staged])
        _progress_bar(
            "Failure evaluation",
            completed_settings,
            total_settings,
        )

    print("Running UIR hard-outage evaluation (1.0)...")
    result = _run_failure_setting(sim, uir_ratio)
    completed_settings += 1
    if result is not None:
        fractions, averaged, by_time = result
        for snapshot in by_time:
            _append_attack_rows(
                uir_rows,
                fractions,
                snapshot.get("time"),
                snapshot.get("scenarios", {}),
                "uir",
            )
        _append_attack_rows(uir_rows, fractions, "avg", averaged, "uir")
    _progress_bar(
        "Failure evaluation",
        completed_settings,
        total_settings,
        done=True,
    )

    _write_csv(
        "Leo_Attack_Simulation_CIR.csv",
        ["degradation_ratio", "time_min", "attack_fraction", "method", "cir"],
        cir_rows,
    )
    _write_csv(
        "Leo_Attack_Simulation_UIR.csv",
        ["time_min", "attack_fraction", "method", "uir"],
        uir_rows,
    )


def run_experiments(sim):
    snapshot_stats_path = _resolve_out_path(SNAPSHOT_STATS_CSV)
    if snapshot_stats_path and os.path.exists(snapshot_stats_path):
        os.remove(snapshot_stats_path)
    sim._snapshot_stats_written = set()
    if _get_config("RUN_HBC_CALCULATION"):
        _write_hbc_results(sim)
    if _get_config("RUN_ATTACK_SIMULATION"):
        _write_attack_results(sim)


def create_sim():
    return LeoHypergraphSim()


def main(config_path=None, use_default=True):
    apply_config(config_path, use_default=use_default)
    warn_if_unset_hash_seed()
    sim = create_sim()
    run_experiments(sim)


if __name__ == "__main__":
    main()
