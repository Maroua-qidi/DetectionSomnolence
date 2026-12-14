"""PERCLOS, clignements et décision : le conducteur s'endort il ?

À chaque image on reçoit l'état des yeux : fermé (True), ouvert (False) ou inconnu (None, yeux pas trouvés).
PERCLOS = part du temps où les yeux sont fermés, sur les 30 dernières secondes.
Les images inconnues ne comptent pas dans le PERCLOS.

Somnolent si PERCLOS > 0.25, ou si 0.15 < PERCLOS < 0.20 avec moins de 10 clignements par minute
(seuils de Zhang et al., 2017).
Alarme aussi dès que les yeux restent fermés 2 secondes : un clignement dure de 0.1 à 0.4 s,
et à 130 km/h on parcourt environ 72 m en 2 s sans voir la route.
"""

from collections import deque


class Surveillance:
    def __init__(self, config):
        self.r = config["somnolence"]
        self.images = deque()            # (temps, état) des 30 dernières secondes
        self.fins_clignements = deque()  # moments où un clignement s'est terminé
        self.debut = None                # temps de la première image
        self.ferme_depuis = None         # début de la fermeture en cours
        self.derniere_alarme = None
        self.clignements = 0
        self.fermetures_longues = 0

    def mettre_a_jour(self, t, ferme):
        """Ajoute une image (temps t en secondes) et renvoie l'état de la surveillance."""
        fenetre = self.r["fenetre_secondes"]
        if self.debut is None:
            self.debut = t
        self.images.append((t, ferme))
        while self.images[0][0] <= t - fenetre:
            self.images.popleft()

        # Fermetures : début quand l'oeil se ferme, fin quand il se rouvre.
        if ferme is True and self.ferme_depuis is None:
            self.ferme_depuis = t
        elif ferme is False and self.ferme_depuis is not None:
            duree = t - self.ferme_depuis
            self.ferme_depuis = None
            if duree <= self.r["clignement_max_secondes"]:
                self.clignements += 1
                self.fins_clignements.append(t)
            else:
                self.fermetures_longues += 1
        while self.fins_clignements and self.fins_clignements[0] <= t - fenetre:
            self.fins_clignements.popleft()

        # PERCLOS et clignements par minute, seulement si la fenêtre est pleine et assez d'yeux vus.
        perclos = clignements_minute = None
        connus = [e for _, e in self.images if e is not None]
        if t - self.debut >= fenetre and len(connus) >= self.r["part_min_connue"] * len(self.images):
            perclos = sum(connus) / len(connus)
            clignements_minute = len(self.fins_clignements) * 60 / fenetre

        somnolent = False
        if perclos is not None:
            bas, haut = self.r["perclos_bande"]
            somnolent = perclos > self.r["perclos_haut"] or (
                bas < perclos < haut and clignements_minute < self.r["clignements_min_par_minute"])
        duree_fermeture = t - self.ferme_depuis if self.ferme_depuis is not None else 0.0
        fermeture_longue = duree_fermeture >= self.r["fermeture_longue_secondes"]
        alerte = somnolent or fermeture_longue

        # Son : pas plus d'une alarme toutes les 3 secondes.
        sonner = alerte and (self.derniere_alarme is None
                             or t - self.derniere_alarme >= self.r["repetition_alarme_secondes"])
        if sonner:
            self.derniere_alarme = t
        return {"perclos": perclos, "clignements_minute": clignements_minute, "clignements": self.clignements,
                "duree_fermeture": duree_fermeture, "somnolent": somnolent,
                "fermeture_longue": fermeture_longue, "alerte": alerte, "sonner": sonner}
