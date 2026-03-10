# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import sys
import os
import random
from contest.capture_agents import CaptureAgent
import contest.util
from contest.game import Directions


def create_team(firstIndex, secondIndex, isRed,
               first='BaseCustomAgent', second='BaseCustomAgent'):
    return [eval(first)(firstIndex), eval(second)(secondIndex)]


class BaseCustomAgent(CaptureAgent):
    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)

        self.start = game_state.get_agent_position(self.index)
        self.walls = game_state.get_walls()
        self.width = self.walls.width
        self.height = self.walls.height

        self.depth_map = {}
        self.dead_ends = set()

        self._calculate_border_depth()
        self._prune_dead_ends()

    def _calculate_border_depth(self):
        mid_x = self.width // 2
        left_border_x = mid_x - 1
        right_border_x = mid_x

        queue = contest.util.Queue()
        for y in range(self.height):
            if not self.walls[left_border_x][y]:
                queue.push(((left_border_x, y), 0))
                self.depth_map[(left_border_x, y)] = 0
            if not self.walls[right_border_x][y]:
                queue.push(((right_border_x, y), 0))
                self.depth_map[(right_border_x, y)] = 0

        while not queue.is_empty():
            current_pos, current_depth = queue.pop()
            x, y = current_pos
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height and not self.walls[nx][ny]:
                    if (nx, ny) not in self.depth_map:
                        self.depth_map[(nx, ny)] = current_depth + 1
                        queue.push(((nx, ny), current_depth + 1))

    def _prune_dead_ends(self):
        degree_map = {}
        queue = contest.util.Queue()
        for x in range(self.width):
            for y in range(self.height):
                if not self.walls[x][y]:
                    neighbors = 0
                    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < self.width and 0 <= ny < self.height and not self.walls[nx][ny]:
                            neighbors += 1
                    degree_map[(x, y)] = neighbors
                    if neighbors == 1:
                        queue.push((x, y))

        while not queue.is_empty():
            current_pos = queue.pop()
            self.dead_ends.add(current_pos)
            x, y = current_pos
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = x + dx, y + dy
                neighbor = (nx, ny)
                if 0 <= nx < self.width and 0 <= ny < self.height and not self.walls[nx][ny]:
                    if neighbor not in self.dead_ends:
                        degree_map[neighbor] -= 1
                        if degree_map[neighbor] == 1:
                            queue.push(neighbor)

    def choose_action(self, game_state):
        self._update_beliefs(game_state)

        current_role = self._determine_tactical_role(game_state)

        actions = game_state.get_legal_actions(self.index)

        food_left = len(self.get_food(game_state).as_list())
        if food_left <= 2:
            best_dist = 9999
            best_action = None
            for action in actions:
                successor = self.get_successor(game_state, action)
                pos2 = successor.get_agent_position(self.index)
                dist = self.get_maze_distance(self.start, pos2)
                if dist < best_dist:
                    best_action = action
                    best_dist = dist
            return best_action if best_action else Directions.STOP

        values = [self._evaluate_state(game_state, a, current_role) for a in actions]
        max_value = max(values)
        best_actions = [a for a, v in zip(actions, values) if v == max_value]

        return random.choice(best_actions)

    def get_successor(self, game_state, action):
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != contest.util.nearest_point(pos):
            return successor.generate_successor(self.index, action)
        return successor

    def _evaluate_state(self, game_state, action, role):
        features = self._get_features(game_state, action, role)
        weights = self._get_weights(role)
        return features * weights

    def _get_features(self, game_state, action, role):
        features = contest.util.Counter()
        successor = self.get_successor(game_state, action)
        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()

        if action == Directions.STOP: features['stop'] = 1
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev: features['reverse'] = 1

        teammates = [successor.get_agent_state(i) for i in self.agentsOnTeam if i != self.index]
        teammate_pos = teammates[0].get_position() if teammates and teammates[0].get_position() else None
        team_has_pacman = my_state.is_pacman or (teammates and teammates[0].is_pacman)

        enemies = [successor.get_agent_state(i) for i in self.get_opponents(successor)]

        if role == 'OFFENSE':
            food_list = self.get_food(successor).as_list()
            capsules = self.get_capsules(successor)

            features['food_remaining'] = len(food_list)
            if len(food_list) > 0:
                features['closest_food_distance'] = min([self.get_maze_distance(my_pos, food) for food in food_list])

            num_carrying = my_state.num_carrying
            dist_to_border = self.depth_map.get(my_pos, 0)
            if my_state.is_pacman and num_carrying > 0:
                features['risk_management'] = dist_to_border * num_carrying

            if not team_has_pacman:
                mid_y = self.height // 2
                target_y = self.height - 2 if self.index == self.agentsOnTeam[0] else 1
                features['lane_deviation'] = abs(my_pos[1] - target_y)
            elif teammate_pos:
                teammate_dist = self.get_maze_distance(my_pos, teammate_pos)
                if teammate_dist < 4:
                    features['teammate_too_close'] = 1

            active_ghosts = [a for a in enemies if
                             not a.is_pacman and a.get_position() is not None and a.scared_timer <= 10]
            huntable_ghosts = [a for a in enemies if
                               not a.is_pacman and a.get_position() is not None and a.scared_timer > 10]

            if len(active_ghosts) > 0:
                min_ghost_dist = min([self.get_maze_distance(my_pos, g.get_position()) for g in active_ghosts])
                if min_ghost_dist <= 5:
                    features['ghost_danger'] = 5 - min_ghost_dist
                    if my_pos in self.dead_ends:
                        features['trapped_in_dead_end'] = 1

                    if len(capsules) > 0:
                        features['panic_capsule_distance'] = min(
                            [self.get_maze_distance(my_pos, cap) for cap in capsules])
            else:
                if len(capsules) > 0:
                    features['routine_capsule_distance'] = min(
                        [self.get_maze_distance(my_pos, cap) for cap in capsules])

            if len(huntable_ghosts) > 0:
                features['scared_ghost_distance'] = min(
                    [self.get_maze_distance(my_pos, g.get_position()) for g in huntable_ghosts])

            invaders = [a for a in enemies if a.is_pacman and a.get_position() is not None]
            if len(invaders) > 0:
                min_invader_dist = min([self.get_maze_distance(my_pos, a.get_position()) for a in invaders])
                if min_invader_dist <= 3:
                    features['local_invader_distance'] = min_invader_dist

        elif role == 'DEFENSE':
            features['on_defense'] = 1 if not my_state.is_pacman else 0
            invaders = [a for a in enemies if a.is_pacman and a.get_position() is not None]
            features['num_invaders'] = len(invaders)

            if len(invaders) > 0:
                min_invader_dist = min([self.get_maze_distance(my_pos, a.get_position()) for a in invaders])
                my_timer = game_state.get_agent_state(self.index).scared_timer

                if my_timer > 5:
                    features['flee_invader_distance'] = min_invader_dist
                elif 0 < my_timer <= 5:
                    features['bait_invader_distance'] = abs(min_invader_dist - 2)
                else:
                    features['closest_invader_distance'] = min_invader_dist

            if teammate_pos and features['num_invaders'] == 0:
                teammate_dist = self.get_maze_distance(my_pos, teammate_pos)
                if teammate_dist < 5:
                    features['teammate_too_close'] = 1

        return features

    def _get_weights(self, role):
        if role == 'OFFENSE':
            return {
                'food_remaining': -100,
                'closest_food_distance': -2,
                'routine_capsule_distance': -3,
                'panic_capsule_distance': -50,
                'risk_management': -1.5,
                'lane_deviation': -3,
                'teammate_too_close': -200,
                'ghost_danger': -50,
                'trapped_in_dead_end': -1000,
                'scared_ghost_distance': -5,
                'local_invader_distance': -500,
                'stop': -100,
                'reverse': -5
            }
        elif role == 'DEFENSE':
            return {
                'on_defense': 100,
                'num_invaders': -1000,
                'flee_invader_distance': 10,
                'bait_invader_distance': -50,
                'closest_invader_distance': -10,
                'teammate_too_close': -100,
                'stop': -100,
                'reverse': -2
            }
        return {}

    def _update_beliefs(self, game_state):
        pass

    def _determine_tactical_role(self, game_state):
        role = 'OFFENSE'
        my_pos = game_state.get_agent_position(self.index)

        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        invaders = [a for a in enemies if a.is_pacman and a.get_position() is not None]

        if len(invaders) > 0:
            my_min_dist = min([self.get_maze_distance(my_pos, a.get_position()) for a in invaders])

            teammate_index = [i for i in self.agentsOnTeam if i != self.index][0]
            teammate_state = game_state.get_agent_state(teammate_index)
            teammate_pos = teammate_state.get_position()

            if teammate_pos is not None:
                teammate_min_dist = min([self.get_maze_distance(teammate_pos, a.get_position()) for a in invaders])
                if my_min_dist < teammate_min_dist or (
                        my_min_dist == teammate_min_dist and self.index < teammate_index):
                    role = 'DEFENSE'
            else:
                role = 'DEFENSE'

        return role