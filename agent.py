class CatCareAgent:
    def choose_action(self, state, cat_name):
        hunger, energy, happiness = state

        if hunger == 2:
            return "eat", f"{cat_name} is very hungry, so feeding is the highest priority."
        elif energy == 0:
            return "sleep", f"{cat_name} has low energy, so sleep is needed."
        elif happiness == 0:
            return "play", f"{cat_name} is unhappy, so play should improve happiness."
        else:
            return "play", f"{cat_name} is stable, so play helps maintain happiness."

    def explain_q_choice(self, cat_name, state, best_action, action_values):
        hunger, energy, happiness = state

        state_description = (
            f"{cat_name} has hunger={hunger}, energy={energy}, "
            f"and happiness={happiness}."
        )

        best_value = action_values[best_action]

        if best_action == "eat":
            action_reason = "The learned policy chose eating, which usually reduces hunger and prevents hunger penalties."
        elif best_action == "sleep":
            action_reason = "The learned policy chose sleeping, which usually restores energy and prevents low-energy penalties."
        elif best_action == "play":
            action_reason = "The learned policy chose playing, which usually improves happiness but may reduce energy."
        elif best_action == "scratch":
            action_reason = "The learned policy chose scratching, which may improve happiness, but it can be risky depending on the cat's reward system."
        else:
            action_reason = "The learned policy selected this action because it had the highest Q-value."

        return (
            f"{state_description}\n\n"
            f"The Q-learning agent recommends `{best_action}` because it has the highest learned value "
            f"for this state: {best_value:.2f}.\n\n"
            f"{action_reason}"
        )