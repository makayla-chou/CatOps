import streamlit as st
import pandas as pd
import plotly.express as px
from agent import CatCareAgent
from q_learning import (
    CAT_CONFIGS,
    train_all_cats,
    evaluate_cat,
    run_random_baseline
)
agent = CatCareAgent()
from agent_mode import AgentMode
agent_mode = AgentMode()

st.set_page_config(
    page_title="WhiskerRL",
    page_icon="🐈",
    layout="wide"
)

st.title("🐈 WhiskerRL: Reinforcement Learning Cat Simulator")

st.write(
    "This dashboard trains and compares three virtual cat agents using Q-learning. "
    "Each cat learns under a different reward system or environment condition."
)



st.markdown("""
### Cat Agents

- **Elie**: balanced reward system
- **Winky**: strict owner reward system with stronger penalties for destructive behavior
- **Celia**: chaotic environment where hunger, energy, and happiness change unpredictably
""")

tab1, tab2, tab3 = st.tabs([
    "Training Dashboard",
    "Agent Mode",
    "Policy Inspector"
])

st.sidebar.header("Training Settings")

episodes = st.sidebar.slider("Episodes", 100, 5000, 1000, step=100)
steps_per_episode = st.sidebar.slider("Steps per Episode", 5, 100, 25, step=5)
alpha = st.sidebar.slider("Learning Rate Alpha", 0.01, 1.0, 0.1)
gamma = st.sidebar.slider("Future Reward Gamma", 0.01, 1.0, 0.9)
epsilon = st.sidebar.slider("Exploration Rate Epsilon", 0.0, 1.0, 0.2)
with tab1:


    if st.button("Train All Cats"):
        q_tables, history_df = train_all_cats(
            episodes=episodes,
            steps_per_episode=steps_per_episode,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon
        )

        st.session_state["q_tables"] = q_tables
        st.session_state["history_df"] = history_df

    if "history_df" in st.session_state:
        history_df = st.session_state["history_df"]
        q_tables = st.session_state["q_tables"]

        st.success("Training complete. Three cats have been professionally inconvenienced.")

        summary_rows = []

        for cat_name in CAT_CONFIGS:
            cat_history = history_df[history_df["cat"] == cat_name]

            first_100_avg = cat_history.head(100)["total_reward"].mean()
            last_100_avg = cat_history.tail(100)["total_reward"].mean()
            improvement = last_100_avg - first_100_avg
            avg_scratch = cat_history.tail(100)["scratch"].mean()

            summary_rows.append({
                "cat": cat_name,
                "condition": CAT_CONFIGS[cat_name]["description"],
                "first_100_avg_reward": round(first_100_avg, 2),
                "last_100_avg_reward": round(last_100_avg, 2),
                "improvement": round(improvement, 2),
                "avg_scratch_last_100": round(avg_scratch, 2)
            })

        summary_df = pd.DataFrame(summary_rows)

        st.subheader("Training Summary")
        st.dataframe(summary_df, use_container_width=True)

        st.subheader("Smoothed Reward Over Time")

        fig_reward = px.line(
            history_df,
            x="episode",
            y="moving_avg_reward",
            color="cat",
            title="50-Episode Moving Average Reward by Cat"
        )

        st.plotly_chart(fig_reward, use_container_width=True)

        st.subheader("Scratch Behavior Over Time")

        fig_scratch = px.line(
            history_df,
            x="episode",
            y="scratch",
            color="cat",
            title="Scratch Count per Episode by Cat"
        )

        st.plotly_chart(fig_scratch, use_container_width=True)

        st.subheader("Action Frequency Comparison")

        action_totals = (
            history_df
            .groupby("cat")[["eat", "sleep", "play", "scratch"]]
            .sum()
            .reset_index()
        )

        action_long = action_totals.melt(
            id_vars="cat",
            value_vars=["eat", "sleep", "play", "scratch"],
            var_name="action",
            value_name="count"
        )

        fig_actions = px.bar(
            action_long,
            x="cat",
            y="count",
            color="action",
            barmode="group",
            title="Total Action Counts by Cat"
        )

        st.plotly_chart(fig_actions, use_container_width=True)

        st.subheader("Evaluate Trained Cats vs Random Baseline")

        if st.button("Run Evaluation"):
            eval_rows = []

            for cat_name, q_table in q_tables.items():
                trained_eval = evaluate_cat(cat_name, q_table)
                random_eval = run_random_baseline(cat_name)

                eval_rows.append({
                    "cat": cat_name,
                    "model": "Q-learning",
                    "avg_reward": trained_eval["total_reward"].mean(),
                    "avg_scratch": trained_eval["scratch"].mean()
                })

                eval_rows.append({
                    "cat": cat_name,
                    "model": "Random baseline",
                    "avg_reward": random_eval["total_reward"].mean(),
                    "avg_scratch": random_eval["scratch"].mean()
                })

            eval_df = pd.DataFrame(eval_rows)
            eval_df["avg_reward"] = eval_df["avg_reward"].round(2)
            eval_df["avg_scratch"] = eval_df["avg_scratch"].round(2)

            st.subheader("Evaluation Results")
            st.dataframe(eval_df, use_container_width=True)

            fig_eval_reward = px.bar(
                eval_df,
                x="cat",
                y="avg_reward",
                color="model",
                barmode="group",
                title="Q-learning Agent vs Random Baseline: Average Reward"
            )

            st.plotly_chart(fig_eval_reward, use_container_width=True)

            fig_eval_scratch = px.bar(
                eval_df,
                x="cat",
                y="avg_scratch",
                color="model",
                barmode="group",
                title="Q-learning Agent vs Random Baseline: Average Scratch Count"
            )

            st.plotly_chart(fig_eval_scratch, use_container_width=True)

        


with tab2:
    st.subheader("Agent Mode: Observe → Plan → Act → Reflect")

    if "q_tables" not in st.session_state:
        st.info("Train the cats first before running Agent Mode.")
    else:
        q_tables = st.session_state["q_tables"]

        agent_cat = st.selectbox(
            "Choose a cat for Agent Mode",
            list(CAT_CONFIGS.keys()),
            key="agent_mode_cat"
        )

        agent_q_table = q_tables[agent_cat]

        st.write("### Set Starting Cat State")

        col1, col2, col3 = st.columns(3)

        with col1:
            agent_hunger = st.selectbox(
                "Hunger",
                [0, 1, 2],
                format_func=lambda x: ["Low", "Medium", "High"][x],
                key="agent_hunger"
            )

        with col2:
            agent_energy = st.selectbox(
                "Energy",
                [0, 1, 2],
                format_func=lambda x: ["Low", "Medium", "High"][x],
                key="agent_energy"
            )

        with col3:
            agent_happiness = st.selectbox(
                "Happiness",
                [0, 1, 2],
                format_func=lambda x: ["Low", "Medium", "High"][x],
                key="agent_happiness"
            )

        agent_state = (agent_hunger, agent_energy, agent_happiness)

        if st.button("Run Agent Reasoning"):
            observation = agent_mode.observe(agent_cat, agent_state)
            plan = agent_mode.plan(observation)
            action = agent_mode.choose_action(agent_state, agent_q_table)

            st.write("### Observation")
            st.write(observation)

            st.write("### Plan")
            for item in plan:
                st.write(f"- {item}")

            st.write("### Chosen Action")
            st.write(f"`{action}`")

            if agent_state in agent_q_table:
                action_values = agent_q_table[agent_state]

                q_value_df = pd.DataFrame({
                    "action": list(action_values.keys()),
                    "q_value": [round(value, 2) for value in action_values.values()]
                })

                st.write("### Q-values Used by Agent")
                st.dataframe(q_value_df, use_container_width=True)

            st.write("### Reflection")

            if action == "eat":
                st.write(f"{agent_cat} is prioritizing hunger. Food has entered the chat.")
            elif action == "sleep":
                st.write(f"{agent_cat} needs energy recovery, so the agent chose sleep.")
            elif action == "play":
                st.write(f"{agent_cat} needs happiness or maintenance, so the agent chose play.")
            elif action == "scratch":
                st.write(f"{agent_cat} chose scratch. Bold strategy. Possibly furniture-hostile.")

with tab3:
    st.subheader("Inspect Learned Policy")

    if "q_tables" not in st.session_state:
        st.info("Train the cats first to inspect their learned policies.")
    else:
        q_tables = st.session_state["q_tables"]

        selected_cat = st.selectbox(
            "Choose a cat",
            list(CAT_CONFIGS.keys()),
            key="policy_selected_cat"
        )

        selected_q_table = q_tables[selected_cat]

        policy_rows = []

        for state, action_values in selected_q_table.items():
            best_action = max(action_values, key=action_values.get)

            policy_rows.append({
                "hunger": state[0],
                "energy": state[1],
                "happiness": state[2],
                "best_action": best_action,
                "eat_value": round(action_values["eat"], 2),
                "sleep_value": round(action_values["sleep"], 2),
                "play_value": round(action_values["play"], 2),
                "scratch_value": round(action_values["scratch"], 2)
            })

        policy_df = pd.DataFrame(policy_rows)
        policy_df = policy_df.sort_values(by=["hunger", "energy", "happiness"])

        st.dataframe(policy_df, use_container_width=True)

        st.subheader("Test a Cat State")

        col1, col2, col3 = st.columns(3)

        with col1:
            test_hunger = st.selectbox(
                "Hunger",
                [0, 1, 2],
                format_func=lambda x: ["Low", "Medium", "High"][x],
                key="policy_hunger"
            )

        with col2:
            test_energy = st.selectbox(
                "Energy",
                [0, 1, 2],
                format_func=lambda x: ["Low", "Medium", "High"][x],
                key="policy_energy"
            )

        with col3:
            test_happiness = st.selectbox(
                "Happiness",
                [0, 1, 2],
                format_func=lambda x: ["Low", "Medium", "High"][x],
                key="policy_happiness"
            )

        test_state = (test_hunger, test_energy, test_happiness)

        if test_state in selected_q_table:
            action_values = selected_q_table[test_state]
            best_action = max(action_values, key=action_values.get)

            st.write(f"### {selected_cat}'s Recommended Action: `{best_action}`")

            q_value_df = pd.DataFrame({
                "action": list(action_values.keys()),
                "q_value": [round(value, 2) for value in action_values.values()]
            })

            st.write("### Q-values for this state")
            st.dataframe(q_value_df, use_container_width=True)

            st.write("### Agent Explanation")

            explanation = agent.explain_q_choice(
                cat_name=selected_cat,
                state=test_state,
                best_action=best_action,
                action_values=action_values
            )

            st.write(explanation)

            st.write("### Reflection")

            if selected_cat == "Elie":
                st.write(
                    "Elie uses the balanced reward system, so the policy usually learns a straightforward care pattern."
                )
            elif selected_cat == "Winky":
                st.write(
                    "Winky has stricter penalties, so the policy should avoid risky behavior like unnecessary scratching."
                )
            elif selected_cat == "Celia":
                st.write(
                    "Celia's chaotic environment makes learning harder because the state can change unpredictably after actions."
                )