# CatOps

WhiskerRL is an interactive reinforcement learning and agentic AI simulator built with Python and Streamlit. The project trains virtual cat agents using Q-learning, compares their behavior across different environment conditions, and adds an agent-style reasoning layer that observes cat states, plans actions, explains decisions, reflects on outcomes, and stores memory.

The goal i$$s to make reinforcement learning easier to visualize through a fun cat-care simulation while still showing real machine learning concepts like reward optimization, policy learning, exploration, evaluation, and baseline comparison.

---

## Project Overview

In WhiskerRL, three virtual cats learn how to choose actions based on their current state:

- **Elie** — balanced reward system  
- **Winky** — strict owner reward system with stronger penalties for bad behavior  
- **Celia** — chaotic environment where hunger, energy, and happiness can change unpredictably  

Each cat has three state values:

```text
hunger
energy
happiness