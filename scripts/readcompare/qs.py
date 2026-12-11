# criterion + decomposed questions (element + attribute), written before seeing any scores
CRIT={
 'F1':"the upper mass of the building is visually separated from the lower mass (the upper volume cantilevers over a recessed or smaller base)",
 'F2':"horizontal ribbon windows: continuous horizontal bands of windows running across most of the facade width",
}
# (question for LVLM, positive caption, negative caption) per sub-attribute
SUB={
 'F1':[
  ("Does the upper part of the building project out beyond the lower part, like a cantilever or overhang?",
   "a building whose upper floors cantilever out over the floors below", "a building whose upper floors are flush with the floors below"),
  ("Is the ground floor recessed, set back, or smaller than the floors above it?",
   "a building with a recessed, set-back ground floor", "a building with a ground floor flush with the facade above"),
  ("Is the ground floor mostly glass or open, so the upper part looks like it floats?",
   "a building with a glazed, transparent ground floor under a solid upper volume", "a building with a solid ground floor"),
  ("Is there a clear horizontal break, such as a deep shadow line or change of material, between the upper part and the lower part?",
   "a building with a strong horizontal break between the upper volume and the base", "a building facade that is continuous from top to bottom"),
  ("Does the upper part look like a separate box placed on top of the lower part?",
   "a building where the upper volume reads as a separate box sitting on a base", "a building that reads as one single block"),
 ],
 'F2':[
  ("Are the windows arranged in continuous horizontal bands?",
   "a facade with continuous horizontal bands of windows", "a facade with separate individual windows"),
  ("Do the window bands run across most of the width of the facade?",
   "a facade with window strips running across the full width", "a facade with windows covering only small parts of the width"),
  ("Are there solid horizontal strips of wall between the window bands?",
   "a facade with alternating horizontal strips of solid wall and glass", "a facade without horizontal wall strips"),
  ("Are the windows separate openings punched into a solid wall?",
   "a solid wall with separate punched windows", "a facade without punched windows"),
  ("Is the facade a full glass curtain wall?",
   "a building with a full glass curtain wall facade", "a building with a mostly solid facade"),
 ],
}
NEUTRAL_Q="Is there a building in this image?"
