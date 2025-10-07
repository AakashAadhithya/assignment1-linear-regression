[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/oTUoB0lL)
# IIT-Madras DA2401 Machine Learning Lab: Assignment-1

# Linear Regression – Optimization Methods

## 📌 Purpose of this Template

This repository is the **starter** for your Assignment-1 submission in GitHub Classroom. You can implement your solution and push your work in this repository. Please free to edit this README.md file as per your requirements.

> **Scope (as per assignment brief):**
> Give an introduction to your repository here: Eg. This repository contains a complete implementation for ...

---

**Important Note:** 
1. TAs will evaluate using **either** the `.ipynb` **or** the `.py` pipeline; **both are mandatory** to submit.
2. All your reports, plots, visualizations, etc pertaining to your solution should be uploaded to this GitHub repository

---

## 📁 Repository Structure

1. ML_lab_assignment_1.pdf is my report which contains my observations and comparisions of models
2. diamonds_combined.csv is data set used for training and testing
3. qn._LBFGS.py contains function implemented using higher order method
4. svrg.py contains function implemented using first order method
5. sgd.py contains function implemented using stochastic gradient descent method
6. pipeline.py : when you run this file it will compare three methods using the above data set and print metrics

---

## 📦 Installation & Dependencies

1. import pandas as pd
2. import numpy as np
3. import matplotlib.pyplot as plt
4. import time
5. from sklearn.linear_model import LinearRegression
6. from sklearn.model_selection import train_test_split
7. from sklearn.metrics import mean_squared_error
8. from sklearn.preprocessing import StandardScaler
9. from sklearn.metrics import r2_score

## ▶️ Running the Code

All experiments should be runnable from the command line **and** reproducible in the notebook.

### A. Command-line (recommended for grading)

* Mention the instructions to run you .py files.

### B. Notebook

Your notebook must:

* Run **top-to-bottom without manual edits**.
* You can add markdown cells, comments to explain your notebook better.
  
---

## You can further add your own sections/titles along with corresponding contents here:

---

## 🧾 Authors

Aakash, DA24B028, IIT Madras (2025–26)


## Best Practices:
* Keep commits with meaningful messages.
* Please do not write all code on your local machine and push everything to GitHub on the last day. The commits in GitHub should reflect how the code has evolved during the course of the assignment.
* Collaborations and discussions with other students is strictly prohibited.
* Code should be modularized and well-commented.

