-- ADR 0013 metadata witness: a face-down Extra monster and a face-up Pendulum are already in EXTRA,
-- and an incoming Extra monster enters from the grave. The SWAP row must be the pre-insert
-- face-down count (1), not the post-insert count (2), and the Pendulum is excluded.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(s.op)
	c:RegisterEffect(e)
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
	Debug.AddCard(84013237,tp,tp,LOCATION_EXTRA,0,POS_FACEDOWN_DEFENSE,true)
	Debug.AddCard(16178681,tp,tp,LOCATION_EXTRA,0,POS_FACEUP,true)
	Debug.AddCard(84013237,tp,tp,LOCATION_GRAVE,0,POS_FACEUP,true)
	Duel.SwapDeckAndGrave(tp)
end
