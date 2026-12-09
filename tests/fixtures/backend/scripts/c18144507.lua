-- Test-only script for ADR 0013 stage 1a fixtures. It places a face-down monster so the capture
-- driver can flip-summon it from the next idle command (MyCard's MSG_FLIPSUMMONING writer).
function c18144507.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(c18144507.op)
	c:RegisterEffect(e)
end
function c18144507.op(e,tp,eg,ep,ev,re,r,rp)
	Debug.AddCard(13039848,tp,tp,LOCATION_MZONE,0,POS_FACEDOWN_DEFENSE,true)
end
