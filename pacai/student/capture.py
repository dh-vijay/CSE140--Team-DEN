import typing

import pacai.capture.gamestate
import pacai.core.action
import pacai.core.agent
import pacai.core.agentinfo
import pacai.core.board
import pacai.core.gamestate
import pacai.pacman.board
import pacai.search.distance
import pacai.util.alias

UNREACHABLE: float = 1000.0
""" Distance used when no path exists. """

DEATH_VALUE: float = -100000.0
""" Value of a state where our agent has been eaten. """

HISTORY_WINDOW: int = 8
""" How many recent positions count towards the anti-dithering penalty. """

HINT_LIFETIME: int = 10
""" How many of our own turns a "food disappeared here" hint stays alive. """

# Switches: set one to False to test without that idea.
USE_HISTORY_PENALTY: bool = True
USE_DEAD_END_AVOIDANCE: bool = True
USE_FOOD_HINT: bool = True
USE_CAPSULES: bool = True
USE_LEAD_DEFENSE: bool = False

LEAD_TO_DEFEND: float = 10.0
""" When our score lead reaches this, the offense comes home and helps defend. """

DANGER_RANGE: float = 4.0
""" Offense only becomes cautious when a ghost is this close (maze distance). """

def create_team() -> list[pacai.core.agentinfo.AgentInfo]:
    """
    Get the agent information that will be used to create a capture team.
    """

    agent1_info = pacai.core.agentinfo.AgentInfo(name = f"{__name__}.SlugOffense")
    agent2_info = pacai.core.agentinfo.AgentInfo(name = f"{__name__}.SlugOffense")

    return [agent1_info, agent2_info]

class _BaseCaptureAgent(pacai.core.agent.Agent):
    """
    Shared one-step lookahead machinery:
    try every legal action, generate the successor state, score it, and take the best.
    """

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)

        self._distances: pacai.search.distance.DistancePreComputer = pacai.search.distance.DistancePreComputer()
        self._team_modifier: int = 0
        self._home_cells: list[pacai.core.board.Position] = []
        self._border: list[pacai.core.board.Position] = []
        self._dead_end_depth: dict[pacai.core.board.Position, int] = {}
        self.history_weight: float = 0.0

    def game_start(self, initial_state: pacai.core.gamestate.GameState) -> None:
        state = typing.cast(pacai.capture.gamestate.GameState, initial_state)
        self._distances.compute(state.board)
        self._team_modifier = state._team_modifier(self.agent_index)

        # Our side's cells, and the cells along our edge of the border.
        board = state.board
        for row in range(board.height):
            for col in range(board.width):
                position = pacai.core.board.Position(row, col)
                if (board.is_wall(position)):
                    continue

                if (state._team_side(position = position) == self._team_modifier):
                    self._home_cells.append(position)

        home_set = set(self._home_cells)
        for position in self._home_cells:
            for (_, neighbor) in board.get_neighbors(position):
                if (neighbor not in home_set):
                    self._border.append(position)
                    break

        self._compute_dead_ends(board)

    def _compute_dead_ends(self, board: pacai.core.board.Board) -> None:
        """
        Compute how deep each cell is inside a dead-end corridor (0 = not in a dead end).
        Done by repeatedly pruning cells with only one remaining exit.
        """

        neighbors: dict[pacai.core.board.Position, list[pacai.core.board.Position]] = {}
        for row in range(board.height):
            for col in range(board.width):
                position = pacai.core.board.Position(row, col)
                if (not board.is_wall(position)):
                    neighbors[position] = [neighbor for (_, neighbor) in board.get_neighbors(position)]

        degree = {position: len(adjacent) for (position, adjacent) in neighbors.items()}
        pruned: set[pacai.core.board.Position] = set()
        stack = [position for (position, count) in degree.items() if (count <= 1)]

        while (len(stack) > 0):
            position = stack.pop()
            if (position in pruned):
                continue

            pruned.add(position)
            self._dead_end_depth[position] = 1 + max([self._dead_end_depth.get(n, 0) for n in neighbors[position] if (n in pruned)] + [0])

            for neighbor in neighbors[position]:
                if (neighbor in pruned):
                    continue

                degree[neighbor] -= 1
                if (degree[neighbor] <= 1):
                    stack.append(neighbor)

    def dist(self, a: pacai.core.board.Position, b: pacai.core.board.Position) -> float:
        """ Maze distance (large if unreachable). """

        return self._distances.get_distance_default(a, b, UNREACHABLE)

    def nearest(self, position: pacai.core.board.Position, targets: typing.Iterable[pacai.core.board.Position]) -> float:
        """ Maze distance to the closest target (large if there are none). """

        return min([self.dist(position, target) for target in targets] + [UNREACHABLE])

    def get_action(self, state: pacai.core.gamestate.GameState) -> pacai.core.action.Action:
        state = typing.cast(pacai.capture.gamestate.GameState, state)

        legal_actions = state.get_legal_actions()
        if (len(legal_actions) == 1):
            return legal_actions[0]

        last_actions = state.get_agent_actions(self.agent_index)
        previous_action = last_actions[-1] if (len(last_actions) > 0) else None
        reverse_action = state.get_reverse_action(previous_action)

        recent = self.last_positions[-HISTORY_WINDOW:]

        best_value = float('-inf')
        best_actions: list[pacai.core.action.Action] = []

        for action in legal_actions:
            successor = typing.cast(pacai.capture.gamestate.GameState, state.generate_successor(action))
            value = self.score_successor(successor, action)

            # Discourage idling, turning around, and revisiting the same few cells (breaks standoffs).
            if (action == pacai.core.action.STOP):
                value -= 50.0
            if ((reverse_action is not None) and (action == reverse_action)):
                value -= 3.0

            new_position = successor.get_agent_position(self.agent_index)
            if ((new_position is not None) and USE_HISTORY_PENALTY):
                value -= self.history_weight * sum(1 for position in recent if (position == new_position))

            if (value > best_value):
                best_value = value
                best_actions = [action]
            elif (value == best_value):
                best_actions.append(action)

        return self.rng.choice(best_actions)

    def score_successor(self, successor: pacai.capture.gamestate.GameState, action: pacai.core.action.Action) -> float:
        """ Score the state that results from taking an action. Higher is better. """

        raise NotImplementedError()

    def dangerous_ghosts(self, state: pacai.capture.gamestate.GameState) -> list[pacai.core.board.Position]:
        """ Positions of opponents that are currently ghosts and not scared (i.e., can eat us when we invade). """

        positions = []
        for (index, position) in state.get_opponent_positions(self.agent_index).items():
            if (state.is_ghost(index) and (not state.is_scared(index))):
                positions.append(position)

        return positions

class SlugDefense(_BaseCaptureAgent):
    """
    Hunts invaders when there are any.
    If none are visible, it heads to where our food last disappeared,
    otherwise it patrols the home border facing the nearest opponent.
    """

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)

        self._previous_food: set[pacai.core.board.Position] | None = None
        self._hint: pacai.core.board.Position | None = None
        self._hint_age: int = 0

    def get_action(self, state: pacai.core.gamestate.GameState) -> pacai.core.action.Action:
        typed_state = typing.cast(pacai.capture.gamestate.GameState, state)

        # Remember where our food disappeared: that is where an invader just was.
        our_food = typed_state.get_food(team_modifier = -self._team_modifier)
        if (self._previous_food is not None):
            eaten = self._previous_food - our_food
            if (len(eaten) > 0):
                self._hint = sorted(eaten)[0]
                self._hint_age = 0
        self._previous_food = our_food

        self._hint_age += 1
        if (self._hint_age > HINT_LIFETIME):
            self._hint = None

        position = typed_state.get_agent_position(self.agent_index)
        if ((position is not None) and (self._hint is not None) and (position == self._hint)):
            self._hint = None

        return super().get_action(state)

    def score_successor(self, successor: pacai.capture.gamestate.GameState, action: pacai.core.action.Action) -> float:
        position = successor.get_agent_position(self.agent_index)
        if (position is None):
            return DEATH_VALUE

        value = 0.0

        # Stay on our side so we remain a ghost.
        if (not successor.is_ghost(self.agent_index)):
            value -= 500.0

        invaders = successor.get_invader_positions(self.agent_index)
        invader_distance = self.nearest(position, invaders.values())

        if (successor.is_scared(self.agent_index)):
            # Scared: we can be eaten, so shadow invaders from a safe distance.
            if (len(invaders) > 0):
                value += 10.0 * min(invader_distance, 3.0)
            return value

        if (len(invaders) > 0):
            value -= 1000.0 * len(invaders)
            value -= 10.0 * invader_distance
            return value

        if (USE_FOOD_HINT and (self._hint is not None)):
            value -= 5.0 * self.dist(position, self._hint)
            return value

        # No invaders in sight: sit on the border cell closest to the nearest opponent.
        opponents = list(successor.get_opponent_positions(self.agent_index).values())
        if ((len(opponents) > 0) and (len(self._border) > 0)):
            target = min(self._border, key = lambda cell: self.nearest(cell, opponents))
            value -= self.dist(position, target)

        return value

class SlugOffense(SlugDefense):
    """
    Eats the opponent's food while keeping away from their ghosts.
    Food is scored the moment it is eaten, so there is no need to carry it home.
    When threatened it falls back toward home, avoids dead ends, and goes for capsules.
    """

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)

        self.history_weight = 1.5
        self._lead_mode: bool = False
        # defending mode
        self._defend_mode: bool = False

    def get_action(self, state: pacai.core.gamestate.GameState) -> pacai.core.action.Action:
        typed_state = typing.cast(pacai.capture.gamestate.GameState, state)

        # if we have an invader, closest agent comes back to defend
        # get invader positions, current position and teammate position
        invaders = typed_state.get_invader_positions(self.agent_index)
        pos = typed_state.get_agent_position(self.agent_index)
        teammate = typed_state.get_ally_positions(self.agent_index)
        # if there are invaders (if not -> skip)
        self._defend_mode = False
        if (len(invaders) != 0):
            # if alive but teammate dead
            if (pos is not None) and (len(teammate) == 0):
                # become defense
                self._defend_mode = True
            # if both agents alive
            elif (pos is not None) and (len(teammate) > 0):
                # self dist
                self_dist = self.nearest(pos, invaders.values())
                # teammate dist
                teammate_dist = self.nearest(list(teammate.values())[0], invaders.values())
                # if self closer
                if (self_dist < teammate_dist):
                    self._defend_mode = True
                # if tie, lower index goes
                elif (self_dist == teammate_dist):
                    if (self.agent_index < (list(teammate.keys())[0])):
                        self._defend_mode = True

        # Decide once per turn: if we are ahead, come home and defend the lead.
        lead = typed_state.get_normalized_score(self.agent_index)
        self._lead_mode = USE_LEAD_DEFENSE and (lead >= LEAD_TO_DEFEND)
        self.history_weight = 0.0 if (self._lead_mode or self._defend_mode) else 1.5

        return super().get_action(state)

    def score_successor(self, successor: pacai.capture.gamestate.GameState, action: pacai.core.action.Action) -> float:
        position = successor.get_agent_position(self.agent_index)
        if (position is None):
            # We got eaten.
            return DEATH_VALUE

        if (self._lead_mode or self._defend_mode):
            # Defend the lead, but do not walk into a ghost on the way home.
            if (successor.is_pacman(self.agent_index)):
                if (self.nearest(position, self.dangerous_ghosts(successor)) <= 1):
                    return DEATH_VALUE / 10.0

            return super().score_successor(successor, action)

        value = successor.get_normalized_score(self.agent_index) * 100.0

        food = successor.get_food(agent_index = self.agent_index)
        if (len(food) == 0):
            return value + 100000.0

        threat = UNREACHABLE
        if (successor.is_pacman(self.agent_index)):
            threat = self.nearest(position, self.dangerous_ghosts(successor))

        if (threat <= 1):
            return value - 5000.0

        # Split the food with our teammate: only chase food we are at least as close to as they are.
        targets = food
        allies = successor.get_ally_positions(self.agent_index)
        if ((len(allies) > 0) and (len(food) > 1)):
            ally_position = list(allies.values())[0]
            mine = [item for item in food if (self.dist(position, item) <= self.dist(ally_position, item))]
            if (len(mine) > 0):
                targets = mine

        # Always keep the full pull toward food.
        value -= self.nearest(position, targets)

        if (threat <= DANGER_RANGE):
            value -= (DANGER_RANGE + 1.0 - threat) * 80.0

            if (threat <= 2):
                value -= 2.0 * self.nearest(position, self._home_cells)

            if (USE_DEAD_END_AVOIDANCE and (threat <= 3)):
                value -= 60.0 * self._dead_end_depth.get(position, 0)

            if (USE_CAPSULES):
                capsules = [capsule for capsule in successor.board.get_marker_positions(pacai.pacman.board.MARKER_CAPSULE)
                        if (successor._team_side(position = capsule) != self._team_modifier)]
                if (len(capsules) > 0):
                    value -= 4.0 * self.nearest(position, capsules)

        return value