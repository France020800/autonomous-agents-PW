"""Agenti con leggi di controllo locali per lo scenario leader--follower."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mas_formation.controllers import (
    FormationController,
    GoalNavigationController,
    PredictiveObstacleAvoidanceController,
)
from mas_formation.models import Agent
from mas_formation.models._vectors import Vector2


@dataclass(kw_only=True)
class FormationAgent(Agent):
    """Controllo di forma e repulsione calcolati dal singolo agente."""

    avoidance: PredictiveObstacleAvoidanceController
    formation_control: FormationController

    def formation_velocity(self, neighbors: Mapping[int, ArrayLike]) -> Vector2:
        return self.formation_control.control_for(self.identifier, self.position, neighbors)

    def formation_ready(self, neighbors: Mapping[int, ArrayLike], tolerance: float) -> bool:
        """Controlla solo gli archi incidenti; non verifica la forma globale."""
        formation = self.formation_control.formation
        return all(
            abs(np.linalg.norm(self.position - np.asarray(neighbors[identifier]))
                - formation.desired_distance(self.identifier, identifier)) <= tolerance
            for identifier in self.formation_control.neighbors(self.identifier)
        )

    def repulsion(self) -> Vector2:
        return self.avoidance.control_for(self.identifier, self.position)

    def obstacle_potential(self) -> float:
        return self.avoidance.potential_for(self.identifier, self.position)


@dataclass(kw_only=True)
class LeaderAgent(FormationAgent):
    """Forma il gruppo, poi guida il moto verso il proprio goal."""

    navigation: GoalNavigationController
    navigation_active: bool = True

    def enable_navigation_if_ready(
        self, neighbors: Mapping[int, ArrayLike], readiness: Mapping[int, bool], tolerance: float,
    ) -> None:
        """Attiva la navigazione una sola volta, dopo le conferme dei vicini."""
        self.navigation_active = self.navigation_active or (
            self.formation_ready(neighbors, tolerance)
            and all(readiness.get(identifier, False) for identifier in neighbors)
        )

    def local_control(self, neighbor_positions: Mapping[int, ArrayLike]) -> Vector2:
        if self.navigation_active:
            motion = self.navigation.velocity({self.identifier: self.position})
        else:
            motion = self.formation_velocity(neighbor_positions)
        return motion + self.repulsion()


@dataclass(kw_only=True)
class FollowerAgent(FormationAgent):
    """Mantiene le distanze dai vicini senza conoscere il goal."""

    def local_control(self, neighbor_positions: Mapping[int, ArrayLike]) -> Vector2:
        return self.formation_velocity(neighbor_positions) + self.repulsion()
