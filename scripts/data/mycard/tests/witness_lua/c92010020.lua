-- ADR 0013 witness fixture: a hand card that can be activated as a chain link from the hand.
-- It stays in the hand during its chain, so the chain term is the only true term.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_QUICK_O)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetRange(LOCATION_HAND)
	e:SetCondition(s.cond)
	e:SetOperation(s.op)
	c:RegisterEffect(e)
end
function s.cond(e,tp,eg,ep,ev,re,r,rp)
	return Duel.GetTurnPlayer()==tp
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
end
