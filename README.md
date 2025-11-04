# HangmanAI

## 📌 Project Overview
This repository presents our solution for the **ML Hackathon**, where we developed a **Hybrid Hangman Agent** that integrates a **Hidden Markov Model (HMM)** with a **Deep Q-Network (DQN)**.

The system learns to play Hangman by:
- Modeling letter transition probabilities using a **language-based HMM**, and  
- Learning an optimal letter-guessing strategy using **reinforcement learning (DQN)**.

This hybrid approach enables the agent to combine **statistical language knowledge** with **adaptive exploration**, improving its decision-making over time.

---

## 🧩 Core Components

### 1. Hidden Markov Model (HMM)
- Trained on `corpus.txt` to capture **character-level trigram transitions**.
- Each HMM state corresponds to two preceding letters `(cᵢ₋₂, cᵢ₋₁)`.
- Outputs probability distributions for the next likely letter.
- Provides the DQN with **language priors** to guide letter prediction.

### 2. Deep Q-Network (DQN)
- **State Representation:**
  - Masked word (one-hot encoded)
  - Guessed letter vector (26-dim binary)
  - Remaining lives
  - HMM next-letter probabilities  
- **Action Space:** 26 discrete actions (a–z)
- **Reward Scheme:**
  | Event | Reward |
  |--------|---------|
  | Correct guess | +2 |
  | Wrong guess | -1 |
  | Repeated guess | -2 |
  | Word solved | +10 |

- **Training Settings:**
  - Optimizer: Adam (lr = 2e-4)
  - γ = 0.99
  - Replay Buffer = 30,000 samples
  - Target Update = every 500 steps
  - ε-greedy decay: 1.0 → 0.05

---

## ⚙️ Project Structure

```
📁 ML_Hackathon/
│
├── corpus.txt                  # Training corpus
├── test.txt                    # Evaluation dataset
│
├── data_prep_and_hmm.py        # Builds and saves HMM models
├── hangman_env.py              # Hangman environment for RL
├── dqn_agent.py                # Deep Q-Network agent implementation
├── baselines.py                # Baseline frequency-based guesser
├── train_dqn.py                # Training loop for DQN agent
├── evaluate_final.py           # Evaluation on test set
│
├── ML_Hackathon.ipynb          # Final Colab notebook (submission)
├── Final_Analysis_Report_Hackathon.pdf  # Project analysis report
└── README.md                   # Documentation
```

---

## 🚀 How to Run (Google Colab Recommended)

### Step 1: Upload project files
Upload all `.py`, `.txt`, and `.pth` model files into `/content/` on Google Colab.

### Step 2: Verify all files exist
```python
!ls /content | grep '.py'
```

### Step 3: Train the DQN
```bash
!python3 /content/train_dqn.py   --corpus /content/corpus.txt   --hmm_out /content/hmm_index.pkl   --use_hmm   --episodes 4000   --eval_every 500   --eval_games 200   --best_model_out /content/BEST_model.pth   --final_model_out /content/dqn_final.pth   --eval_log /content/eval_log.csv
```

### Step 4: Evaluate on test set
```bash
!python3 /content/evaluate_final.py   --model /content/BEST_model.pth   --hmm /content/hmm_index.pkl   --eval_games 2000
```

### Step 5: Visualize Results
```python
import pandas as pd, matplotlib.pyplot as plt
edf = pd.read_csv('/content/eval_log.csv')
plt.plot(edf['episode'], edf['win_rate'])
plt.title('Win Rate over Episodes')
plt.xlabel('Episode'); plt.ylabel('Win Rate (%)')
plt.grid(True)
plt.show()
```

---

## 📊 Evaluation Results

| Metric | Result |
|--------|--------|
| Games Played | 2000 |
| Wins | 97 |
| Losses | 1903 |
| Success Rate | **4.85%** |
| Avg Wrong Guesses/Game | 5.92 |
| Avg Repeated Guesses/Game | 0.00 |
| Final Score | **-59,098.00** |

### Performance by Word Length
| Length | Win Rate (%) |
|--------|---------------|
| 3–6 | 2–4% |
| 10–13 | 5–9% |
| 15–18 | 6–17% |
| 22 | 100% (rare outlier) |

---

## 💡 Key Insights
- **HMM priors** improve guessing efficiency but cannot fully compensate for unseen long words.
- **Sparse rewards** limit the agent’s ability to learn nuanced strategies.
- **Replay buffer and target networks** stabilize training, though DQN convergence remains slow for text-based tasks.
- **Zero repeated guesses** shows strong state memory and avoidance of redundant actions.

---

## 🔮 Future Improvements
- Implement **Double DQN or Dueling DQN** for better Q-value stability.  
- Replace HMM with **Transformer or LSTM-based language priors**.  
- Add **Prioritized Experience Replay** for efficient learning.  
- Increase training episodes beyond 8000 for stronger convergence.  
- Introduce **reward shaping** for partial word completions.

---

## 🏁 Conclusion
This project demonstrates a successful hybridization of **probabilistic language modeling (HMM)** and **reinforcement learning (DQN)** to tackle the Hangman problem.  
Although the **success rate (4.85%)** remains modest, the experiment proves the feasibility of blending statistical and deep RL techniques for symbolic reasoning tasks.

---

## 👩‍💻 Contributors
- **R Sanjandeep**
- **Prithviraj K C**
- **Pruthviraj**
- **R Vijaynarasimha Nayak**
