-- ADR 0013 witness fixture: a deck card carrying a static EFFECT_PUBLIC effect. The predicate's
-- location gate must make the public bit false; the candidate census still sees the key.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_SINGLE)
	e:SetCode(EFFECT_PUBLIC)
	c:RegisterEffect(e)
end
