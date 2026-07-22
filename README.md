pour utiliser ce repo :

Fichier csv avec toutes les variables/tous les patients
-> la première ligne : nom des variables
-> la deuxième ligne : type de la variable "continue", "cat", "ord", "heure"
-> troisième et + : valeur pour les différents patients

Pipeline dvc avec le fichier dvc.yaml :
lancer avec dvc repro (vérifier toutes les dépendances entre les stages)

Explication des stages :
 - prepare_processed : préparation du dataset processé

 - vae_cat_search : recherche des meilleurs hyperparamètres pour le vae des variables catégorielles/ordinales
 - vae_cat_train : entraînement du vae avec les meilleurs hyperparamètres trouvés
 - vae_cat_decode : décodage du vae catégoriel/ordinal (juste un stage de vérification)

 - vae_cont_search : recherche des meilleurs hyperparamètres pour le vae des variables continues
 - vae_cont_train : entraînement du vae avec les meilleurs hyperparamètres trouvés
 - vae_cont_decode : décodage du vae continue (juste un stage de vérification)

 - copy_latents : copier latents pour couche attention
 - train_fusion : entrainer couche attention
 - encode_joint_latents : concaténer latents avec couche attention
 - reconstruct_joint_latents : décodage du vae combiné (stage de vérification)

 - prepare_conditions : préparation variables de conditionnement pour le modèle de diffusion
 - diffusion_search : recherche des meilleurs hyperparamètres pour le modèle de diffusion
 - diffusion_run : entraînement du modèle de diffusion avec les meilleurs hyperparamètres

 - decode_joint_latents : création du .csv final