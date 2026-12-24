# Context

Il s'agit de construire un modele low-cost de detection d'objet qui fonctionne
en dessous de 50 M d'operations et de multiplication par image de taille
640x640.

Ce modele doit etre performant, plus performant que l'existant sur des images
de taille 640x640. Ce modele sera destiné à etre deployer dans des equipements
Edge (à faible puissance de calcul) et ne disposant aucun autre matériel
d'accélération comme Coral, etc.

Pour correctement fonctionner, nous allons programmer des algorithmes
de pretraitement utilisés en vision par ordinateur qui vont alléger la tâche
au modèle. Ce qui nous permettra d'avoir un modele hyper optimisé
qui n'aura pas besoin de trop de paramètre ou n'aura plus besoin de trop
d'opération pour généraliser.

Les algorithmes de pretraitement doivent etre vectorisé 

> NOTE: Vectoriser toutes les operations sans exception de pretraitement
> afin de permettre l'exportation complet du graphe du modele + preprocessing
> + preprocessing complet en ONNX. Au moment du chargement, on aura plus a coder
> ces operations de preprocessing et de postprocessing dans le technologie
> utilisée en deployement.
> Optimiser les operations vectorisées de pretraitement.

Nos algorithme de preprocessing nous permetrait d'avoir deux cannaux d'images
qui iront dans le reseaux : l'image comportant les caracteristiques
sur les formes d'objets detectés obtenu après seuillage et l'image comportant
les caracteristiques sur les variations et repartition des couleurs de l'image
originelle.
