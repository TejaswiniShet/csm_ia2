# simulation.py
# SimPy-based pharmacy queue simulation (discrete-event)
import simpy
import numpy as np
import pandas as pd


class PharmacySimulation:
    def __init__(
        self,
        num_pharmacists=2,
        arrival_rate_per_hour=12,
        service_rate_per_hour=6,
        sim_time_minutes=8 * 60,
        budget=500,
        pharmacist_cost_per_hour=100,
        waiting_penalty_per_minute=0.5,
        random_seed=None,
        burst_config=None,
        break_config=None,
    ):
        """
        PharmacyQueue Simulation

        Parameters
        ----------
        num_pharmacists : int
        arrival_rate_per_hour : float  (customers per hour)
        service_rate_per_hour : float  (customers per hour per pharmacist)
        sim_time_minutes : int (simulation length in minutes)
        budget : float ($)
        pharmacist_cost_per_hour : float ($ per hour per pharmacist)
        waiting_penalty_per_minute : float ($ per customer per minute waiting)
        random_seed : int | None
        burst_config : dict | None  (keys: start_minute, duration_min, multiplier)
        break_config : dict | None  (keys: break_minute, break_duration_min, num_pharmacists_on_break)
        """
        self.num_pharmacists = int(num_pharmacists)
        self.arrival_rate_per_min = arrival_rate_per_hour / 60.0
        self.service_rate_per_min = service_rate_per_hour / 60.0
        self.sim_time = int(sim_time_minutes)
        self.budget = float(budget)
        self.pharmacist_cost_per_hour = float(pharmacist_cost_per_hour)
        self.waiting_penalty_per_minute = float(waiting_penalty_per_minute)
        self.random_seed = None if random_seed in (None, 0) else int(random_seed)
        self.burst_config = burst_config or {}
        self.break_config = break_config or {}

        # Metrics / tracking
        self.wait_times = []            # list of wait times (minutes)
        self.service_start_times = []   # service start times (env.now)
        self.service_end_times = []     # service end times (env.now)
        self.queue_lengths = []         # sampled queue length each minute
        self.customers_served = 0
        self.total_service_time = 0.0   # sum of service durations
        self.time_indexed_queue = []    # optional time series (per minute)
        self._rng = np.random.RandomState(self.random_seed) if self.random_seed is not None else np.random

    # -------------------------
    # Process definitions
    # -------------------------
    def customer_arrival(self, env, pharmacists):
        """Generates customers according to (time-varying) Poisson process."""
        cid = 0
        while True:
            # avoid zero arrival rate
            lam = max(1e-9, self.arrival_rate_per_min)
            # apply burst multiplier if in burst window
            if self.burst_config:
                start = self.burst_config.get("start_minute", None)
                dur = self.burst_config.get("duration_min", 0)
                mult = self.burst_config.get("multiplier", 1.0)
                if start is not None and start <= env.now < start + dur:
                    lam = lam * mult

            inter_arrival = self._rng.exponential(1.0 / lam) if lam > 0 else float("inf")
            # If inter_arrival is fractional minutes, SimPy supports float timeouts.
            yield env.timeout(inter_arrival)
            cid += 1
            env.process(self.customer_service(env, cid, pharmacists))

    def customer_service(self, env, customer_id, pharmacists):
        """Customer requests pharmacist, waits, is served, then leaves. Service time exponential."""
        arrival_time = env.now
        with pharmacists.request() as req:
            yield req
            # start service
            start_service = env.now
            wait = start_service - arrival_time
            self.wait_times.append(wait)
            self.service_start_times.append(start_service)

            # sample service time (exponential with mean 1/mu)
            mu = max(1e-9, self.service_rate_per_min)
            service_time = self._rng.exponential(1.0 / mu) if mu > 0 else 0.0
            yield env.timeout(service_time)

            end_service = env.now
            self.service_end_times.append(end_service)
            self.customers_served += 1
            self.total_service_time += service_time

    def monitor_queue(self, env, pharmacists):
        """Record queue length every minute (discrete sampling)."""
        while True:
            # queue length is number waiting (not including in-service)
            self.queue_lengths.append(len(pharmacists.queue))
            # record also combined occupancy: in-service count = capacity - available
            self.time_indexed_queue.append({
                "time": env.now,
                "queue_len": len(pharmacists.queue),
                "in_service": max(0, pharmacists.count)
            })
            yield env.timeout(1.0)

    def _hold_resource_for_break(self, env, pharmacists, break_duration):
        """
        Simulate a pharmacist break by requesting the resource for the break duration.
        This holds capacity for that time (effectively reduces available servers).
        """
        with pharmacists.request() as req:
            yield req
            yield env.timeout(break_duration)
        # after exiting with-block, capacity is restored automatically

    def random_event_burst(self, env):
        """If burst_config present, nothing to do here (handled in arrival generator).
        This method exists for API consistency and potential logging."""
        return

    def random_event_break(self, env, pharmacists):
        """Schedule pharmacist breaks if break_config provided.
        We'll schedule 'num_pharmacists_on_break' break-hold processes at the configured minute.
        """
        if not self.break_config:
            return
        start = self.break_config.get("break_minute", None)
        duration = self.break_config.get("break_duration_min", 0)
        num_on_break = self.break_config.get("num_pharmacists_on_break", 1)
        if start is None:
            return
        yield env.timeout(start)
        # start break-holder processes that will acquire resource units
        for _ in range(num_on_break):
            env.process(self._hold_resource_for_break(env, pharmacists, duration))

    # -------------------------
    # Run & metrics
    # -------------------------
    def run(self, enable_random_events=True, collect_time_series=True):
        """Execute the simulation, return a metrics dict."""
        # seed RNGs
        if self.random_seed is not None:
            np.random.seed(self.random_seed)

        env = simpy.Environment()
        pharmacists = simpy.Resource(env, capacity=self.num_pharmacists)

        # start core processes
        env.process(self.customer_arrival(env, pharmacists))
        env.process(self.monitor_queue(env, pharmacists))

        # random events
        if enable_random_events:
            if self.break_config:
                env.process(self.random_event_break(env, pharmacists))
            # bursts handled in arrival generator via burst_config

        # run
        env.run(until=self.sim_time)

        # compute metrics and return
        return self.calculate_metrics()

    def calculate_metrics(self):
        """Compute summary metrics from collected samples."""
        avg_wait = float(np.mean(self.wait_times)) if self.wait_times else 0.0
        median_wait = float(np.median(self.wait_times)) if self.wait_times else 0.0
        max_wait = float(np.max(self.wait_times)) if self.wait_times else 0.0

        avg_queue = float(np.mean(self.queue_lengths)) if self.queue_lengths else 0.0
        max_queue = float(np.max(self.queue_lengths)) if self.queue_lengths else 0.0

        # Cost: pharmacist hours + waiting penalty
        # pharmacist cost: num_pharmacists * cost_per_hour * (sim_time_minutes / 60)
        pharmacist_hours = self.num_pharmacists * (self.sim_time / 60.0)
        pharmacist_cost = pharmacist_hours * self.pharmacist_cost_per_hour
        waiting_cost = sum(self.wait_times) * self.waiting_penalty_per_minute
        total_cost = pharmacist_cost + waiting_cost

        # utilization: total_service_time / (num_pharmacists * sim_time)
        utilization = (self.total_service_time / (self.num_pharmacists * self.sim_time)) * 100.0 if self.num_pharmacists * self.sim_time > 0 else 0.0

        # satisfaction: percent of served customers with wait < 10 min
        satisfaction = self.calculate_satisfaction()

        return {
            "avg_wait_time": avg_wait,
            "median_wait_time": median_wait,
            "max_wait_time": max_wait,
            "avg_queue_length": avg_queue,
            "max_queue_length": max_queue,
            "customers_served": int(self.customers_served),
            "utilization": utilization,
            "total_cost": total_cost,
            "satisfaction_score": satisfaction,
            "pharmacist_cost": pharmacist_cost,
            "waiting_cost": waiting_cost,
            "queue_length_time_series": list(self.queue_lengths),
            "wait_times": list(self.wait_times),
        }

    def calculate_satisfaction(self):
        """Return percent of customers with wait < 10 minutes."""
        if not self.wait_times:
            return 0.0
        satisfied = sum(1 for w in self.wait_times if w < 10.0)
        return (satisfied / len(self.wait_times)) * 100.0
