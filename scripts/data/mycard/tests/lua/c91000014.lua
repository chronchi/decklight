-- ADR 0013 1a.0 positive case: SELECT_COUNTER after adding counters to our own monsters.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(s.op)
	c:RegisterEffect(e)
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
	local g=Duel.GetMatchingGroup(nil,tp,LOCATION_MZONE,0,nil)
	for c in aux.Next(g) do c:AddCounter(0x1001,2) end
	Duel.RemoveCounter(tp,1,0,0x1001,1,REASON_EFFECT)
end
