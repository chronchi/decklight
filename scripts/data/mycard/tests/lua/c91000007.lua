-- ADR 0013 1a.0 positive case: two optional triggers force a SELECT_CHAIN prompt.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_TRIGGER_O+EFFECT_TYPE_SINGLE)
	e:SetCode(EVENT_TO_GRAVE)
	e:SetRange(LOCATION_GRAVE)
	e:SetOperation(s.op)
	c:RegisterEffect(e)
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
end
