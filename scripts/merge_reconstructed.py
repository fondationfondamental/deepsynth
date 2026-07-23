import pandas as pd

# Load reconstructed files
df_cat = pd.read_csv("exp/vae_cat/reconstructed_cat.csv")
df_cont = pd.read_csv("exp/vae_continue/reconstructed_cont.csv")

# Concatenate
df_merged = pd.concat([df_cat, df_cont], axis=1)

# Save
df_merged.to_csv("exp/joint_latents/reconstructed.csv", index=False)
print(f"Merged {len(df_cat)} rows, {len(df_merged.columns)} columns")
print(f"Saved to exp/joint_latents/reconstructed.csv")
