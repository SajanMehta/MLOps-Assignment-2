# -*- coding: utf-8 -*-
"""
This file is to convert the raw data into version 1 by adding a total lift column
"""

# Import statements

import wandb
import pandas as pd
import datetime

run = wandb.init(project="assignment-2", job_type = "create-dataset")

artifact = wandb.Artifact(name="athletes", type="dataset")
artifact.add_file(r"C:\Users\Sajan\OneDrive\Documents\UChicago\MLOps\Assignment 2\Data\athletes.csv")

run.log_artifact(artifact, aliases=["raw", "latest"])
run.finish()

run2 = wandb.init(project="assignment-2", job_type="load-dataset")
art = run2.use_artifact("smehta15-university-of-chicago/mlops-datasets/athletes:raw")
path = art.download()
data = pd.read_csv(f"{path}/athletes.csv")
run2.finish()
# Data preparation #

data["event_timestamp"] = pd.to_datetime(datetime.now())
data = data[(data['pullups'] < 100) & (data['pullups'] >=0)]
data = data[data['weight'] < 1500]
data = data[data['gender'] != '--']
data = data[data['age'] >= 18]
data = data[(data['height'] < 96) & (data['height'] > 48)]

data = data[(data['deadlift'] > 0) & (data['deadlift'] <= 1105)|((data['gender'] == 'Female') \
             & (data['deadlift'] <= 636))]
data = data[(data['candj'] > 0) & (data['candj'] <= 395)]
data = data[(data['snatch'] > 0) & (data['snatch'] <= 496)]
data = data[(data['backsq'] > 0) & (data['backsq'] <= 1069)]

data.to_csv(r"C:\Users\Sajan\OneDrive\Documents\UChicago\MLOps\Assignment 2\Data\complete.csv", index = False)

run3 = wandb.init(project="assignment-2", job_type="create-dataset")

artifact = wandb.Artifact(name="athletes", type="dataset")
artifact.add_dir(r"C:\Users\Sajan\OneDrive\Documents\UChicago\MLOps\Assignment 2\Data")

run3.log_artifact(artifact, aliases=["v6", "latest"])
run3.finish()



