class AgentMode:
    def __init__(self):
        pass

    def observe(self, cat_name, state):
        hunger, energy, happiness = state

        return {
            "cat": cat_name,
            "hunger": hunger,
            "energy": energy,
            "happiness": happiness
        }

    def plan(self, observation):
        priorities = []

        if observation["hunger"] == 2:
            priorities.append("Reduce hunger first")
        if observation["energy"] == 0:
            priorities.append("Restore energy")
        if observation["happiness"] == 0:
            priorities.append("Improve happiness")

        if not priorities:
            priorities.append("Maintain stable condition")

        return priorities

    def choose_action(self, state, q_table=None):
        hunger, energy, happiness = state

        if q_table and state in q_table:
            return max(q_table[state], key=q_table[state].get)

        if hunger == 2:
            return "eat"
        elif energy == 0:
            return "sleep"
        elif happiness == 0:
            return "play"
        else:
            return "play"

    def reflect(self, cat_name, action, reward, state_after):
        if reward > 0:
            return f"{action} helped {cat_name}. The agent should remember this as a useful action."
        elif reward == 0:
            return f"{action} had a neutral effect on {cat_name}. The agent may need more context next time."
        else:
            return f"{action} did not work well for {cat_name}. The agent should adjust its strategy."